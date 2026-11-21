#!/usr/bin/env bash
# M5: vLLM 전용 venv 준비 — 컨테이너 디스크(/root/venvs/vllm)에 vLLM 0.30.0 설치
#   Pod를 끄면 /root가 사라짐 → Pod를 새로 켤 때마다 한 번 실행 (이미 설치돼 있으면 확인만 하고 끝)
#
# 사용
#   수업 시작 때 백그라운드로 : bash setup_vllm.sh --bg
#   진행 확인                 : tail -f /workspace/setup_vllm.log
#     Ctrl+C는 보기만 끝냄
#     설치는 계속
#   끝났는지 확인             : tail -n 1 /workspace/setup_vllm.log → [성공] 또는 [실패] 한 줄
#   터미널에서 바로           : bash setup_vllm.sh
#     끝날 때까지 기다림
#     같은 내용이 로그에도 남음
#
# 설치 내용
#   2026-11-11 의존성 풀이 기준
#   패키지 196개
#   모두 빌드 없이 설치
#   받는 양 약 5.5GB
#   vLLM 0.30.0 CUDA 12.9 빌드(GitHub 릴리스 휠)
#   torch 2.13.0+cu129, torchvision 0.28.0+cu129, torchaudio 2.11.0+cu129, torchcodec 0.16.0+cu129
#   - PyPI의 vllm 0.30.0은 CUDA 13.0 빌드(드라이버 580 이상 필요) → CUDA 12.x 드라이버에서도 도는 12.9 빌드를 씀
#   - 공용 venv(/root/venvs/course, torch 2.8.0)와 torch 버전이 달라 venv를 따로 둠(같은 venv에 넣지 말 것)
#
# 환경 변수로 바꿀 수 있는 값
#   VLLM_VENV         /root/venvs/vllm (start_vllm_server.sh, serving_utils.py도 같은 변수를 봄)
#   VLLM_SETUP_LOG    /workspace/setup_vllm.log
#   VLLM_CONSTRAINTS  (선택) 패키지 버전을 고정한 파일 경로 → uv pip install --constraint 로 넘김
#   AXLAB_UV_CACHE    /root/.cache/uv (uv 캐시, 볼륨이 아닌 컨테이너 디스크에 둠)
#
# 기호
#   venv: 파이썬 가상환경
#   휠(whl): 미리 빌드된 파이썬 패키지 파일
#   cu129: CUDA 12.9용 빌드
#   uv: 파이썬 패키지 설치 도구
#   PyPI: 파이썬 패키지 저장소
#   GB: 10^9바이트
set -uo pipefail

VLLM_VERSION=0.30.0
VLLM_VENV=${VLLM_VENV:-/root/venvs/vllm}
LOG=${VLLM_SETUP_LOG:-/workspace/setup_vllm.log}
WHEEL="https://github.com/vllm-project/vllm/releases/download/v$VLLM_VERSION/vllm-$VLLM_VERSION%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl"
TORCH_INDEX=https://download.pytorch.org/whl/cu129
TORCH_PINS=("torch==2.13.0+cu129" "torchvision==0.28.0+cu129" "torchaudio==2.11.0+cu129" "torchcodec==0.16.0+cu129")
NEED_GB=15   # 설치에 필요한 컨테이너 디스크 여유(추정, 받는 양 5.5GB를 풀면 10GB를 넘음)
PY="$VLLM_VENV/bin/python"
REASON=""    # 실패 이유(맨 끝 [실패] 줄에 적음)
export UV_CACHE_DIR=${AXLAB_UV_CACHE:-/root/.cache/uv}
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}   # 큰 휠(수백 MB)을 받다가 끊기지 않게

# 로그 파일: 볼륨에 못 쓰면 컨테이너 디스크로 옮김
mkdir -p "$(dirname "$LOG")" 2>/dev/null
if ! : >> "$LOG" 2>/dev/null; then LOG=/root/setup_vllm.log; fi

case "${1:-}" in
    "") ;;
    --bg)
        nohup bash "$0" > /dev/null 2>&1 &
        echo "백그라운드에서 설치 시작(pid $!)"
        echo "  진행 확인: tail -f $LOG"
        echo "  끝 확인  : tail -n 1 $LOG  → [성공] 또는 [실패]"
        exit 0 ;;
    -h|--help) sed -n '2,/^set -uo/{/^set -uo/!p}' "$0"; exit 0 ;;
    *) echo "[중단] 모르는 옵션: $1 (쓸 수 있는 옵션: --bg)"; exit 2 ;;
esac

say() { echo "$(date '+%H:%M:%S') $*"; }

check_installed() {   # 설치가 끝난 venv인지 확인: vLLM 버전, torch의 CUDA 12.x 빌드, GPU 사용 가능 (0 = 모두 맞음)
    [ -x "$PY" ] && [ -x "$VLLM_VENV/bin/vllm" ] || return 3
    [ -x "$VLLM_VENV/bin/ninja" ] || { echo "ninja 없음(vLLM 기동 때 커널 빌드에 씀) → 더 설치"; return 3; }
    PYTHONUTF8=1 "$PY" - "$VLLM_VERSION" <<'PYEOF'
import sys

try:
    import torch
    import vllm
except Exception as error:
    print(f"임포트 실패: {type(error).__name__}: {error}")
    sys.exit(3)
cuda_build = torch.version.cuda or "없음"
gpu_ok = torch.cuda.is_available()
print(f"vllm {vllm.__version__}, torch {torch.__version__}, CUDA 빌드 {cuda_build}, GPU 사용 가능 {gpu_ok}")
if vllm.__version__.split("+")[0] != sys.argv[1] or not cuda_build.startswith("12."):
    sys.exit(3)   # 다른 버전이 깔려 있음 → 다시 설치
if not gpu_ok:
    sys.exit(4)   # 설치는 맞지만 GPU를 못 씀
PYEOF
}

main() {
    local out rc avail
    say "=== vLLM $VLLM_VERSION 준비 → $VLLM_VENV"
    out=$(check_installed 2>&1); rc=$?
    if [ "$rc" -eq 0 ]; then
        say "[OK]   이미 설치됨 : $out"
        return 0
    fi
    if [ "$rc" -eq 4 ]; then
        say "[정보] $out"
        REASON="설치는 돼 있지만 torch가 GPU를 못 씀 — nvidia-smi, 드라이버 확인"
        return 1
    fi

    # ---------- 1. 도구와 환경 ----------
    if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
        REASON="Linux x86_64 전용 (지금: $(uname -s) $(uname -m))"; return 1
    fi
    if ! command -v uv >/dev/null 2>&1; then
        REASON="uv 명령 없음 — bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh 를 먼저 실행"; return 1
    fi
    say "[OK]   uv      : $(uv --version 2>&1 | head -1), 캐시 $UV_CACHE_DIR"
    if nvidia-smi -L >/dev/null 2>&1; then
        say "[OK]   GPU     : $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
    else
        say "[경고] nvidia-smi 실패 — 설치는 계속하지만 vLLM 서버는 GPU가 있어야 뜸"
    fi

    # ---------- 2. 디스크 여유 (컨테이너 디스크) ----------
    if ! mkdir -p "$(dirname "$VLLM_VENV")"; then
        REASON="$(dirname "$VLLM_VENV") 폴더를 만들 수 없음"; return 1
    fi
    avail=$(df -Pk "$(dirname "$VLLM_VENV")" | awk 'NR==2 {print int($4 / 1048576)}')
    if [ "${avail:-0}" -lt "$NEED_GB" ]; then
        REASON="디스크 여유 ${avail:-?}GB < 필요 ${NEED_GB}GB ($(dirname "$VLLM_VENV")) — 안 쓰는 모델 삭제 또는 Container Disk 확장"
        return 1
    fi
    say "[OK]   디스크  : 여유 ${avail}GB (필요 ${NEED_GB}GB)"

    # ---------- 3. venv ----------
    if [ -f "$VLLM_VENV/pyvenv.cfg" ]; then
        say "[OK]   venv    : $VLLM_VENV (있던 것에 이어서 설치)"
    else
        if [ -e "$VLLM_VENV" ] && [ -n "$(ls -A "$VLLM_VENV" 2>/dev/null)" ]; then
            REASON="$VLLM_VENV 가 venv가 아닌 폴더 — 비우거나 VLLM_VENV를 바꿀 것"; return 1
        fi
        if ! uv venv --python 3.12 "$VLLM_VENV"; then
            REASON="uv venv 실패"; return 1
        fi
        say "[OK]   venv    : $VLLM_VENV (새로 만듦)"
    fi

    # ---------- 4. 설치 (vLLM 휠 + torch 계열은 CUDA 12.9 빌드로 고정) ----------
    #   torch 계열 4개는 +cu129 버전으로 못 박음 → PyTorch 색인에서만 받음
    #   나머지는 PyPI
    #   --index-strategy unsafe-best-match: 두 색인을 함께 보고 조건에 맞는 버전을 고름(PyTorch 색인에는 일부 패키지만 있음)
    local args=(--python "$PY" "vllm @ $WHEEL" "${TORCH_PINS[@]}" ninja
                --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match)
    if [ -n "${VLLM_CONSTRAINTS:-}" ]; then
        if [ ! -f "$VLLM_CONSTRAINTS" ]; then
            REASON="VLLM_CONSTRAINTS 파일 없음: $VLLM_CONSTRAINTS"; return 1
        fi
        args+=(--constraint "$VLLM_CONSTRAINTS")
        say "[정보] 버전 고정 파일 사용: $VLLM_CONSTRAINTS"
    fi
    say "=== uv pip install (받는 양 약 5.5GB, 수 분 걸림)"
    if ! uv pip install "${args[@]}"; then
        REASON="uv pip install 실패 — 네트워크, 디스크 확인 후 다시 실행(받아 둔 것은 이어서 씀)"; return 1
    fi

    # ---------- 5. 확인 ----------
    out=$(check_installed 2>&1); rc=$?
    say "[정보] $out"
    if [ "$rc" -eq 4 ]; then
        REASON="설치는 끝났지만 torch가 GPU를 못 씀 — nvidia-smi, 드라이버 확인"; return 1
    fi
    if [ "$rc" -ne 0 ]; then
        REASON="설치 뒤 확인 실패(vllm $VLLM_VERSION, CUDA 12.x 빌드가 아님)"; return 1
    fi
    echo "--- 설치된 패키지 버전(uv pip freeze) ---"
    uv pip freeze --python "$PY" 2>/dev/null
    echo "--- 끝 ---"
    return 0
}

run() {   # 본문을 돌리고 맨 끝에 [성공] / [실패] 한 줄을 남김
    local t0 rc
    t0=$(date +%s)
    main; rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "[성공] vLLM $VLLM_VERSION 준비 완료, $VLLM_VENV, $(( $(date +%s) - t0 ))초, $(date '+%F %T')"
    else
        echo "[실패] $REASON, 로그: $LOG, $(date '+%F %T')"
    fi
    return "$rc"
}

# 같은 설치가 이미 돌고 있으면 겹쳐 돌리지 않음(백그라운드 실행 중에 한 번 더 부른 경우)
LOCK="$(dirname "$VLLM_VENV")/.setup_vllm.lock"
mkdir -p "$(dirname "$LOCK")" 2>/dev/null
if command -v flock >/dev/null 2>&1 && exec 9> "$LOCK"; then
    if ! flock -n 9; then
        echo "[진행 중] 다른 setup_vllm.sh가 설치하는 중 — 진행 확인: tail -f $LOG"
        exit 3
    fi
fi

run 2>&1 | tee -a "$LOG"
exit "${PIPESTATUS[0]}"
