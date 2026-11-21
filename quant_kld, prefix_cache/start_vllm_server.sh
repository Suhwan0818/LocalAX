#!/usr/bin/env bash
# M5 실습 1, 2: vLLM 서버 켜기
#   전용 venv(/root/venvs/vllm, setup_vllm.sh가 만듦)의 vllm을 백그라운드로 실행
# 사용: bash start_vllm_server.sh [모델] [UTIL]
#   모델  기본 Qwen/Qwen3-4B-Instruct-2507
#   UTIL  GPU 메모리 중 vLLM이 예약할 비율
#         기본 0.85
#         24GB면 약 20.4GB
#         46GB에서 같은 예산은 약 0.45
#   준비 대기: bash wait_server.sh vllm
#   끄기: bash stop_server.sh vllm
#   로그: results/logs/vllm-server.log
#   pid 파일: results/logs/vllm.pid
# 한 번에 추론 서버 하나만: llama-server(ex02, ex03, ex06)나 SGLang이 떠 있으면 먼저 끌 것
# 환경 변수
#   VLLM_VENV: 기본 /root/venvs/vllm
#   HOST: 기본 127.0.0.1
#   PORT: 기본 9500
#   vLLM 기본 포트 8000은 Pod 템플릿의 HTTP 서비스 포트라 쓰지 않음 (실습 포트는 9500~9600 범위)
# 기호
#   UTIL: --gpu-memory-utilization 값
#   pid: 프로세스 번호
#   venv: 파이썬 가상환경
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
MODEL="${1:-Qwen/Qwen3-4B-Instruct-2507}"; UTIL="${2:-0.85}"   # 24GB × 0.85 ≈ 20.4GB 예약
HOST="${HOST:-127.0.0.1}"; PORT="${PORT:-9500}"
VLLM_VENV="${VLLM_VENV:-/root/venvs/vllm}"
LOG_DIR=results/logs; mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/vllm-server.log"; PID_FILE="$LOG_DIR/vllm.pid"

if [ ! -x "$VLLM_VENV/bin/vllm" ]; then
  echo "[ERR] vLLM 없음($VLLM_VENV/bin/vllm) → bash setup_vllm.sh 로 설치 (진행 확인: tail -f /workspace/setup_vllm.log)" >&2
  exit 1
fi
# pid 파일의 프로세스가 지금도 vLLM이면 이미 켜져 있는 것 (Pod를 새로 켜면 파일만 남아 다른 프로세스를 가리킬 수 있어 명령줄까지 확인)
if [ -f "$PID_FILE" ]; then
  OLD_PID="$(cat "$PID_FILE")"
  if [ -r "/proc/$OLD_PID/cmdline" ] && tr '\0' ' ' < "/proc/$OLD_PID/cmdline" | grep -q vllm; then
    echo "[안내] 이미 실행 중(pid $OLD_PID) → 준비 확인: bash wait_server.sh vllm, 다시 켜려면 먼저 bash stop_server.sh vllm"
    exit 0
  fi
fi
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
  echo "[ERR] 포트 $PORT 를 이미 다른 프로그램이 쓰는 중 → 확인: ss -ltnp | grep :$PORT" >&2
  exit 1
fi

# 모델 캐시는 컨테이너 디스크(/root/hf)로 — 볼륨(/workspace)은 파일 잠금, rename이 안 될 수 있음
case "${HF_HOME:-}" in ""|/workspace/*) export HF_HOME="${AXLAB_HF_HOME:-/root/hf}" ;; esac
export HF_HUB_CACHE="$HF_HOME/hub"
# 이미지 기본값
# vLLM venv에는 hf_transfer가 없음
unset HF_HUB_ENABLE_HF_TRANSFER

# vLLM이 실행 중에 부르는 도구(커널 빌드용 ninja 등)를 이 venv에서 찾게 함
#   vllm을 절대 경로로 실행하면 venv의 bin이 PATH에 없어 'No such file or directory: ninja'로 죽음
export PATH="$VLLM_VENV/bin:$PATH"
if ! command -v ninja >/dev/null 2>&1; then
  echo "[ERR] ninja 없음($VLLM_VENV/bin/ninja) → bash setup_vllm.sh 다시 실행 (ninja를 더 설치함)" >&2
  exit 1
fi

# setsid: 새 세션으로 띄움 → 터미널을 닫아도 살아 있고, 끌 때 자식 프로세스까지 한 묶음으로 끌 수 있음
RUN=nohup; if command -v setsid >/dev/null 2>&1; then RUN=setsid; fi
$RUN "$VLLM_VENV/bin/vllm" serve "$MODEL" --host "$HOST" --port "$PORT" --served-model-name local-llm \
  --gpu-memory-utilization "$UTIL" --max-model-len 8192 --max-num-seqs 64 \
  > "$LOG" 2>&1 < /dev/null &
echo $! > "$PID_FILE"
echo "기동 중(pid $(cat "$PID_FILE")): tail -f $LOG  (준비: bash wait_server.sh vllm)"
