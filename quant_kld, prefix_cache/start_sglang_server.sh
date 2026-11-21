#!/usr/bin/env bash
# M5 ex06 비교(선택): SGLang 서버 켜기
#   RadixAttention 기본 on
#   전용 venv(/root/venvs/sglang)
# 사용: bash start_sglang_server.sh [모델] [--disable-radix-cache]
#   모델  기본 Qwen/Qwen3-4B-Instruct-2507
#         모델 뒤에 적은 옵션은 SGLang에 그대로 넘김
#   준비 대기: bash wait_server.sh sglang
#   끄기: bash stop_server.sh sglang
#   로그: results/logs/sglang-server.log
#   pid 파일: results/logs/sglang.pid
# 비교용: 같은 모델을 --disable-radix-cache 로 다시 띄워 ex06을 같은 조건으로 다시 측정
# 한 번에 추론 서버 하나만: vLLM, llama-server가 떠 있으면 먼저 끌 것
# 환경 변수
#   SGLANG_VENV: 기본 /root/venvs/sglang
#   HOST: 기본 127.0.0.1
#   PORT: 기본 9530
# 기호
#   RadixAttention: 요청들의 공통 접두부 KV를 트리로 재사용하는 SGLang의 프리픽스 캐시
#   pid: 프로세스 번호
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
MODEL="${1:-Qwen/Qwen3-4B-Instruct-2507}"; shift || true
HOST="${HOST:-127.0.0.1}"; PORT="${PORT:-9530}"
SGLANG_VENV="${SGLANG_VENV:-/root/venvs/sglang}"
LOG_DIR=results/logs; mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/sglang-server.log"; PID_FILE="$LOG_DIR/sglang.pid"

if [ ! -x "$SGLANG_VENV/bin/python" ]; then
  echo "[ERR] SGLang 없음($SGLANG_VENV/bin/python) → 설치(vLLM과 torch 버전이 달라 venv를 따로 둠):" >&2
  echo "      uv venv --python 3.12 $SGLANG_VENV && uv pip install --python $SGLANG_VENV/bin/python 'sglang[all]==0.5.10.post1'" >&2
  exit 1
fi
# pid 파일의 프로세스가 지금도 SGLang이면 이미 켜져 있는 것 (Pod를 새로 켜면 파일만 남을 수 있어 명령줄까지 확인)
if [ -f "$PID_FILE" ]; then
  OLD_PID="$(cat "$PID_FILE")"
  if [ -r "/proc/$OLD_PID/cmdline" ] && tr '\0' ' ' < "/proc/$OLD_PID/cmdline" | grep -q sglang; then
    echo "[안내] 이미 실행 중(pid $OLD_PID) → 옵션을 바꿔 다시 켜려면 먼저 bash stop_server.sh sglang"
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
# SGLang venv에는 hf_transfer가 없을 수 있음
unset HF_HUB_ENABLE_HF_TRANSFER

# SGLang이 실행 중에 부르는 도구(ninja 등)를 이 venv에서 찾게 함
export PATH="$SGLANG_VENV/bin:$PATH"

# setsid: 새 세션으로 띄움 → 터미널을 닫아도 살아 있고, 끌 때 자식 프로세스까지 한 묶음으로 끌 수 있음
RUN=nohup; if command -v setsid >/dev/null 2>&1; then RUN=setsid; fi
$RUN "$SGLANG_VENV/bin/python" -m sglang.launch_server --model-path "$MODEL" --host "$HOST" --port "$PORT" \
  --mem-fraction-static 0.8 --context-length 8192 "$@" > "$LOG" 2>&1 < /dev/null &
echo $! > "$PID_FILE"
echo "기동 중(pid $(cat "$PID_FILE")): tail -f $LOG  (준비: bash wait_server.sh sglang)"
