#!/usr/bin/env bash
# start_vllm_server.sh, start_sglang_server.sh로 켠 서버 끄기
# 사용: bash stop_server.sh vllm|sglang
#   pid 파일의 프로세스에 TERM(끝내라는 신호) → 30초 뒤에도 살아 있으면 KILL(강제 종료, 자식 프로세스 포함)
#   그래도 GPU 메모리가 남으면: pkill -f vllm (또는 sglang, llama-server) → nvidia-smi 로 확인
# 기호
#   pid: 프로세스 번호
#   TERM, KILL: 프로세스에 보내는 종료 신호
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
NAME="${1:?사용: bash stop_server.sh vllm|sglang}"
case "$NAME" in vllm|sglang) ;; *) echo "알 수 없는 이름: $NAME (vllm 또는 sglang)" >&2; exit 2 ;; esac
PID_FILE="results/logs/$NAME.pid"
[ -f "$PID_FILE" ] || { echo "pid 파일 없음: $PID_FILE (이미 종료?)"; exit 0; }
PID="$(cat "$PID_FILE")"
case "$PID" in ""|*[!0-9]*) echo "pid 파일 내용이 숫자가 아님: $PID_FILE → 파일만 지움"; rm -f "$PID_FILE"; exit 0 ;; esac

# pid 파일은 볼륨에 남음 → Pod를 새로 켠 뒤에는 같은 번호가 다른 프로세스일 수 있어 명령줄에 서버 이름이 있는지 확인
if ! kill -0 "$PID" 2>/dev/null; then
  rm -f "$PID_FILE"; echo "$NAME 이미 종료됨(pid $PID), pid 파일 정리"; exit 0
fi
if ! { [ -r "/proc/$PID/cmdline" ] && tr '\0' ' ' < "/proc/$PID/cmdline" | grep -q "$NAME"; }; then
  rm -f "$PID_FILE"; echo "pid $PID 는 $NAME 서버가 아님(이전 Pod의 pid 파일) → 파일만 지움"; exit 0
fi

alive() { kill -0 "$PID" 2>/dev/null || kill -0 -- "-$PID" 2>/dev/null; }   # 본체 또는 같은 묶음의 자식이 살아 있음
kill "$PID" 2>/dev/null || true
for _ in $(seq 30); do alive || break; sleep 1; done
if alive; then
  kill -9 -- "-$PID" 2>/dev/null || true   # start 스크립트가 setsid로 띄운 묶음(본체 + 자식) 전체
  kill -9 "$PID" 2>/dev/null || true
fi
rm -f "$PID_FILE"
echo "$NAME 종료(pid $PID). GPU 확인: nvidia-smi"
