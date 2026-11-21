#!/usr/bin/env bash
# start_vllm_server.sh, start_sglang_server.sh로 켠 서버가 준비될 때까지 기다림
# 사용: bash wait_server.sh vllm|sglang [TIMEOUT초]   (기본 900초)
#   /health가 200이 되면 "준비 완료"
#   첫 기동은 모델 적재, CUDA graph 캡처로 수 분 걸림
#   서버가 먼저 죽으면 로그 마지막 30줄을 보여 주고 끝냄
# 기호
#   /health: 서버 준비 상태 확인 주소(준비되면 200)
#   pid: 프로세스 번호
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
NAME="${1:?사용: bash wait_server.sh vllm|sglang [TIMEOUT초]}"; TIMEOUT="${2:-900}"
case "$NAME" in
  vllm) PORT="${PORT:-9500}" ;;
  sglang) PORT="${PORT:-9530}" ;;
  *) echo "알 수 없는 이름: $NAME (vllm 또는 sglang)" >&2; exit 2 ;;
esac
PID_FILE="results/logs/$NAME.pid"; LOG="results/logs/$NAME-server.log"

health_ok() {   # /health가 200이면 성공, curl이 없으면 bash 내장 TCP로 같은 요청을 보냄
  if command -v curl >/dev/null 2>&1; then
    curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" > /dev/null
  else
    local line
    exec 3<>"/dev/tcp/127.0.0.1/$PORT" || return 1
    printf 'GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n' >&3
    IFS= read -r -t 2 line <&3 || line=""
    exec 3<&- 3>&-
    case "$line" in *" 200"*) return 0 ;; *) return 1 ;; esac
  fi
}

for ((i = 0; i < TIMEOUT; i++)); do
  if health_ok 2>/dev/null; then echo "$NAME 준비 완료(${i}s)"; exit 0; fi
  if [ ! -f "$PID_FILE" ]; then
    echo "[ERR] $PID_FILE 없음 — 먼저 bash start_${NAME}_server.sh" >&2; exit 1
  fi
  if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "[ERR] $NAME 프로세스 종료됨 — 로그: $LOG" >&2; tail -n 30 "$LOG" >&2 || true
    # 마지막 줄들은 겉 오류만 보일 때가 많음 → 원인으로 보이는 줄을 따로 보여 줌
    CAUSE="$(grep -E ' ERROR |Error:' "$LOG" 2>/dev/null | grep -v 'Engine core initialization failed' | awk '!seen[$0]++' | tail -n 3 || true)"
    if [ -n "$CAUSE" ]; then echo "--- 원인으로 보이는 줄 ---" >&2; echo "$CAUSE" >&2; fi
    exit 1
  fi
  if [ $((i % 30)) -eq 29 ]; then   # 30초마다 진행 상황 한 줄
    echo "  기다리는 중 $((i + 1))s, $(tail -n 1 "$LOG" 2>/dev/null | cut -c1-110)"
  fi
  sleep 1
done
echo "[ERR] ${TIMEOUT}초 안에 준비 안 됨 — 로그: $LOG" >&2; exit 1
