#!/usr/bin/env bash
# RunPod 부팅 때 0~3회 공통 venv를 컨테이너 디스크에 만듦 (커스텀 이미지 없이 uv로 설치)
# 템플릿 이미지: runpod/pytorch:1.4.1-cu1281-torch280-ubuntu2204
#   Python 3.12 · torch 2.8.0+cu128(시스템 Python에 설치됨) · uv · CUDA 12.8.1(nvcc) 포함
#   torch·triton·nvidia-*는 시스템 Python 것을 재사용(--system-site-packages) → 부팅마다 받는 양 약 0.2GB
#   pyproject의 torch==2.8.0은 이 이미지에 맞춘 값. 템플릿 태그를 바꾸면 pyproject·uv.lock도 함께 바꿀 것
#   (버전이 다르면 torch까지 venv에 받는 일반 설치로 넘어감 — 약 4GB 더 받음)
#   llama.cpp 빌드 도구도 이미지에 있음: git · cmake · build-essential · libssl-dev(apt) · nvcc(/usr/local/cuda/bin, 이미지 PATH)
#     빠지면 7절이 root에서 apt-get으로 설치(nvcc 제외 — CUDA devel 이미지 필요)
#
# 배치
#   볼륨 /workspace     ax_courses(code·pyproject·uv.lock) · .env · .gitconfig · llama.cpp(소스·빌드 결과)
#                       볼륨에서 rename·실행 비트가 안 되면(글로벌 볼륨) llama.cpp는 빌드 사본 tar 한 파일만 둠(AXLAB_LLAMA_PACK)
#   컨테이너 디스크     venv(AXLAB_VENV) · uv 캐시 — Pod를 끄면 사라지고 부팅 때 다시 만듦
#                       HF 캐시·토큰(HF_HOME) — 글로벌 볼륨은 파일 잠금·rename 미지원. Pod를 끄면 사라져 hf download로 다시 받음
#                       llama.cpp(위 경우만 · AXLAB_LLAMA_LOCAL) — 부팅 때 볼륨의 tar를 풀어 씀(빌드는 처음 한 번)
#
# 사용법
#   템플릿 Container Start Command(설치는 백그라운드, SSH·Jupyter는 바로 뜸):
#     bash -c 'bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh > /workspace/pod_setup.log 2>&1 & exec /start.sh'
#   터미널에서 직접: bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh [--no-llama]
#     --no-llama   llama.cpp 확인·빌드 생략(0·1회만 할 때)
#   결과: /workspace/setup_status.txt — [실패]가 있으면 강사에게 알림
#   새 터미널은 ~/.bashrc가 venv를 켜고 UV_PROJECT_ENVIRONMENT·UV_NO_SYNC를 지정함
#     → 각 주차 폴더(week0~3 · week2_3)에서 README대로 pyc exNN_q.py (TODO 없는 실습은 exNN.py)
#   단축 명령 pyc = venv의 python → pyc exNN_q.py · hf = venv의 hf → hf download <모델>
#   venv 경로·pyc·UV_PROJECT_ENVIRONMENT는 4회 이후 이미지(/root/venvs/course)와 같음
#   이 스크립트가 만들지 않은 venv(이미지에 구워진 course 등)는 지우지도 덮어쓰지도 않음
#
# 환경 변수로 바꿀 수 있는 값
#   AXLAB_VENV        /root/venvs/course
#   AX_COURSES        이 스크립트의 상위 폴더(/workspace/ax_courses)
#   AXLAB_SYS_PYTHON  python3.12 (torch가 설치된 시스템 Python)
#   AXLAB_UV_CACHE    /root/.cache/uv (이미지 기본 UV_CACHE_DIR=/workspace/.cache/uv는 볼륨이라 덮어씀)
#   AXLAB_HF_HOME     /root/hf (이미지 기본 /workspace/.cache/huggingface는 볼륨이라 덮어씀)
#   LLAMA_CPP_SRC     /workspace/llama.cpp      LLAMA_CPP_DIR  $LLAMA_CPP_SRC/build/bin
#   LLAMA_CPP_REF     b11583                    CUDA_ARCHS     86;89;90;120 (runpod/Dockerfile과 같음)
#   AXLAB_LLAMA_LOCAL /root/llama.cpp (볼륨에서 빌드·실행이 안 될 때 빌드할 컨테이너 디스크 위치)
#                     볼륨 빌드를 아예 건너뛰려면 LLAMA_CPP_SRC=/root/llama.cpp (빌드 후 아래 사본을 남김)
#   AXLAB_LLAMA_PACK  /workspace/llama.cpp-<LLAMA_CPP_REF>-build.tar.gz (그때 볼륨에 남기는 빌드 사본 · 지우면 다시 빌드)
#   미리 만든 빌드 사본 llama.cpp-<LLAMA_CPP_REF>-build.tar.gz가 이 스크립트 폴더(_shared) 또는 바로 상위 폴더에 있으면
#     → 그 사본을 /root/llama.cpp에 풀어 씀: 빌드 도구 점검 · apt-get · git clone · 빌드(수십 분) · 볼륨 사본 저장을 생략
#     찾는 순서: 이 스크립트 폴더 → 상위 폴더 → AXLAB_LLAMA_PACK · 풀기에 실패하면 다음 후보 → 모두 안 되면 빌드
#   AXLAB_BUILD_JOBS  llama.cpp 병렬 빌드 수 (기본: nproc · cgroup CPU 할당 · 메모리 2GiB당 1 중 최솟값)
#   AXLAB_STATUS · AXLAB_BASHRC  점검 결과 파일 · 환경 변수를 적을 셸 시작 파일
#   AXLAB_BIN         /usr/local/bin (pyc·hf를 만들 폴더 · 컨테이너 디스크라 부팅마다 다시 만듦)
set -uo pipefail

DO_LLAMA=1
for a in "$@"; do
    case "$a" in
        --no-llama) DO_LLAMA=0 ;;
        -h|--help) sed -n '2,/^set -uo/{/^set -uo/!p}' "$0"; exit 0 ;;
        *) echo "[중단] 모르는 옵션: $a"; exit 1 ;;
    esac
done

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AX_COURSES=${AX_COURSES:-$(cd "$HERE/.." && pwd)}
AXLAB_VENV=${AXLAB_VENV:-/root/venvs/course}
SYS_PY=${AXLAB_SYS_PYTHON:-python3.12}
export UV_CACHE_DIR=${AXLAB_UV_CACHE:-/root/.cache/uv}
export HF_HOME=${AXLAB_HF_HOME:-/root/hf}
export LLAMA_CPP_SRC=${LLAMA_CPP_SRC:-/workspace/llama.cpp}
export LLAMA_CPP_DIR=${LLAMA_CPP_DIR:-$LLAMA_CPP_SRC/build/bin}
export GIT_CONFIG_GLOBAL=${GIT_CONFIG_GLOBAL:-/workspace/.gitconfig}
LLAMA_CPP_REF=${LLAMA_CPP_REF:-b11583}
CUDA_ARCHS=${CUDA_ARCHS:-86;89;90;120}
LLAMA_LOCAL=${AXLAB_LLAMA_LOCAL:-/root/llama.cpp}
LLAMA_PACK_NAME=llama.cpp-$LLAMA_CPP_REF-build.tar.gz
LLAMA_PACK=${AXLAB_LLAMA_PACK:-/workspace/$LLAMA_PACK_NAME}   # 빌드 후 사본을 남기는 곳
LLAMA_PACKS=()   # 풀어 쓸 사본 후보(중복 제거): 이 스크립트 폴더 → 바로 상위 폴더 → LLAMA_PACK
for p in "$HERE/$LLAMA_PACK_NAME" "$(dirname "$HERE")/$LLAMA_PACK_NAME" "$LLAMA_PACK"; do
    [[ " ${LLAMA_PACKS[*]} " == *" $p "* ]] || LLAMA_PACKS+=("$p")
done
STATUS=${AXLAB_STATUS:-/workspace/setup_status.txt}
BASHRC=${AXLAB_BASHRC:-$HOME/.bashrc}
BIN_DIR=${AXLAB_BIN:-/usr/local/bin}
LOCK_DIR=$AX_COURSES/week0   # 0~3회 pyproject·uv.lock이 같으므로 한 곳에서 설치
# 교재 zip에 든 회차 폴더의 것을 씀(week2_3: 2회 앞부분 ex00~ex03 · week3: 2회 전체 실습 · 평면 배치, week3/code_linux: 옛 배치)
for d in week0 week0/code_linux week1 week2 week2_3 week3 week3/code_linux; do
    if [ -f "$AX_COURSES/$d/uv.lock" ]; then LOCK_DIR=$AX_COURSES/$d; break; fi
done

T_ALL=$(date +%s)
LINES=()
say() { echo "$*"; LINES+=("$*"); }
write_status() {   # $1=상태 제목
    {
        echo "# AX연구소 2차수 Pod 준비 ($1)  $(date '+%F %T %Z')"
        echo "# [실패]가 있으면 강사에게 알릴 것. 전체 로그: /workspace/pod_setup.log"
        printf '%s\n' "${LINES[@]}"
    } > "$STATUS.tmp" || return 0
    # 글로벌 볼륨은 덮어쓰기 rename이 안 될 수 있음 → mv가 실패하면 내용을 직접 씀(읽는 쪽이 잠깐 빈 파일을 볼 수 있음)
    mv -f "$STATUS.tmp" "$STATUS" 2>/dev/null || { cat "$STATUS.tmp" > "$STATUS"; rm -f "$STATUS.tmp"; }
}
vpy() { if [ -x "$AXLAB_VENV/bin/python" ]; then echo "$AXLAB_VENV/bin/python"; else echo "$AXLAB_VENV/Scripts/python.exe"; fi; }
mkdir -p "$(dirname "$STATUS")" "$HF_HOME" 2>/dev/null
LINES=("[진행 중] venv 설치 중 — 끝나면 이 파일이 다시 쓰임")
write_status "진행 중"; LINES=()

# ---------- 1. 셸 환경(~/.bashrc). 컨테이너 디스크라 부팅마다 다시 씀 · 설치 중에 연 터미널도 변수는 받음 ----------
write_bashrc() {   # axlab 블록만 지금 값으로 다시 씀(7절이 llama.cpp 경로를 컨테이너 디스크로 바꾸면 한 번 더 부름)
    {
        [ -f "$BASHRC" ] && sed '/^# >>> axlab pod_setup_uv >>>$/,/^# <<< axlab pod_setup_uv <<<$/d' "$BASHRC"
        cat <<EOF
# >>> axlab pod_setup_uv >>>
export UV_PROJECT_ENVIRONMENT=$AXLAB_VENV
export UV_NO_SYNC=1      # uv run이 venv를 다시 맞추지 않게(torch는 시스템 Python 것 · 설치는 pod_setup_uv_linux.sh가 함)
export UV_CACHE_DIR=$UV_CACHE_DIR
export HF_HOME=$HF_HOME HF_HUB_CACHE=$HF_HOME/hub
export LLAMA_CPP_SRC=$LLAMA_CPP_SRC LLAMA_CPP_DIR=$LLAMA_CPP_DIR
export GIT_CONFIG_GLOBAL=$GIT_CONFIG_GLOBAL
unset HF_HUB_ENABLE_HF_TRANSFER   # 이미지 기본값. venv에는 hf_transfer를 넣지 않음
grep -q '^\[진행 중\]' "$STATUS" 2>/dev/null && echo "[axlab] 환경 설치 중 — cat $STATUS (끝나면 새 터미널을 열 것)"
[ -f "$AXLAB_VENV/bin/activate" ] && . "$AXLAB_VENV/bin/activate"
# <<< axlab pod_setup_uv <<<
EOF
    } > "$BASHRC.axlab.tmp" && mv -f "$BASHRC.axlab.tmp" "$BASHRC"
}
write_bashrc
say "[OK]   셸 설정 : $BASHRC (venv · UV_NO_SYNC · HF_HOME=$HF_HOME)"

# 단축 명령 pyc·hf: 별칭이 아닌 실행 파일 → 스크립트·gpulock -- pyc ... 안에서도 동작
# HF 경로를 직접 지정 → ~/.bashrc가 적용되지 않은 터미널에서도 모델이 볼륨으로 가지 않음
mkdir -p "$BIN_DIR" 2>/dev/null
make_shim() {   # $1=명령 이름  $2=venv 안의 실행 파일 이름
    printf '%s\n' '#!/bin/sh' \
        "# pod_setup_uv_linux.sh가 부팅마다 만듦: 0~3회 공통 venv의 $2 (4회 이후 이미지의 pyc와 같은 경로)" \
        "V='$AXLAB_VENV'" \
        "export HF_HOME='$HF_HOME' HF_HUB_CACHE='$HF_HOME/hub'" \
        'unset HF_HUB_ENABLE_HF_TRANSFER' \
        "for p in \"\$V/bin/$2\" \"\$V/Scripts/$2.exe\"; do [ -x \"\$p\" ] && exec \"\$p\" \"\$@\"; done" \
        "echo \"[$1] venv 준비 전 — cat $STATUS\" >&2; exit 1" > "$BIN_DIR/$1.tmp" 2>/dev/null \
    && chmod +x "$BIN_DIR/$1.tmp" && mv -f "$BIN_DIR/$1.tmp" "$BIN_DIR/$1"
}
if make_shim pyc python && make_shim hf hf; then
    say "[OK]   단축    : pyc·hf → $AXLAB_VENV ($BIN_DIR)"
else
    say "[경고] $BIN_DIR 에 pyc·hf 를 못 만듦 — pyc 대신 uv run python 사용"
fi

# ---------- 2. GPU ----------
if nvidia-smi -L >/dev/null 2>&1; then
    say "[OK]   GPU     : $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
else
    say "[실패] nvidia-smi 실패 — GPU 실습은 안 됨"
fi

# ---------- 3. 시스템 torch가 uv.lock과 같은지 → 재사용(sys) 또는 일반 설치(full) ----------
[ -f "$LOCK_DIR/uv.lock" ] || { say "[실패] $LOCK_DIR/uv.lock 없음 — ax_courses를 볼륨에 올렸는지 확인"; write_status "실패"; exit 1; }
lock_torch=$(sed -n '/^name = "torch"$/{n;s/^version = "\(.*\)"$/\1/p;}' "$LOCK_DIR/uv.lock" | head -1)
sys_torch=$("$SYS_PY" -c 'import torch; print(torch.__version__)' 2>/dev/null)
if [ -n "$sys_torch" ] && [ "$sys_torch" = "$lock_torch" ]; then
    MODE=sys
    say "[OK]   torch   : 시스템 $sys_torch 재사용 ($(command -v "$SYS_PY"))"
else
    MODE=full
    say "[경고] torch   : 시스템 '${sys_torch:-없음}' ≠ uv.lock '$lock_torch' — venv에 torch까지 설치(약 4GB 더 받음)"
fi

# ---------- 4. venv (컨테이너 디스크) ----------
t0=$(date +%s)
want=false; [ "$MODE" = sys ] && want=true
cfg="$AXLAB_VENV/pyvenv.cfg"
mark="$AXLAB_VENV/.axlab_pod_setup_uv"   # 이 스크립트가 만든 venv 표시. 표시 없는 venv는 지우거나 uv sync로 덮어쓰지 않음
if [ -f "$cfg" ] && [ ! -f "$mark" ]; then
    say "[실패] $AXLAB_VENV 는 이 스크립트가 만든 venv가 아님(4회 이후 이미지의 course 등) — 그대로 둠. AXLAB_VENV를 바꿀 것"
    write_status "실패"; exit 1
fi
if [ -f "$cfg" ] && grep -qiE "^include-system-site-packages *= *$want" "$cfg"; then
    say "[OK]   venv    : $AXLAB_VENV (있던 것 사용)"
else
    if [ -e "$AXLAB_VENV" ] && [ ! -f "$cfg" ] && [ -n "$(ls -A "$AXLAB_VENV" 2>/dev/null)" ]; then
        say "[실패] $AXLAB_VENV 가 venv가 아닌 폴더 — 비우거나 AXLAB_VENV를 바꿀 것"; write_status "실패"; exit 1
    fi
    [ -f "$cfg" ] && rm -rf "$AXLAB_VENV"   # 설정이 다른 venv(pyvenv.cfg가 있는 폴더)만 지우고 다시 만듦
    mkdir -p "$(dirname "$AXLAB_VENV")"
    if [ "$MODE" = sys ]; then
        uv venv --python "$(command -v "$SYS_PY")" --system-site-packages "$AXLAB_VENV" \
            || { say "[실패] uv venv 실패"; write_status "실패"; exit 1; }
    else
        uv venv --python 3.12 "$AXLAB_VENV" || { say "[실패] uv venv 실패"; write_status "실패"; exit 1; }
    fi
    touch "$mark"
fi

# ---------- 5. 패키지 (uv.lock 그대로) ----------
skip=()
if [ "$MODE" = sys ]; then
    while read -r p; do skip+=(--no-install-package "$p"); done \
        < <(sed -n 's/^name = "\(torch\|triton\|nvidia-[^"]*\)"$/\1/p' "$LOCK_DIR/uv.lock" | sort -u)
fi
if (cd "$LOCK_DIR" && UV_PROJECT_ENVIRONMENT="$AXLAB_VENV" uv sync --frozen "${skip[@]}"); then
    say "[OK]   uv sync : $(( $(date +%s) - t0 ))초 (venv 생성 포함 · 제외 패키지 $(( ${#skip[@]} / 2 ))개)"
else
    say "[실패] uv sync 실패 — 네트워크 · uv.lock 확인"; write_status "실패"; exit 1
fi
# uv sync가 venv를 다시 만들면 시스템 site-packages 설정이 사라짐 → torch를 못 찾음
if [ "$MODE" = sys ] && ! grep -qiE '^include-system-site-packages *= *true' "$cfg"; then
    say "[실패] venv의 include-system-site-packages가 꺼짐 — torch를 못 찾음"; write_status "실패"; exit 1
fi

# ---------- 6. 임포트 · CUDA ----------
if out=$(PYTHONUTF8=1 "$(vpy)" - "$AXLAB_VENV" <<'PY' 2>&1
import importlib, os, sys
real = lambda p: os.path.normcase(os.path.realpath(p))
venv = real(sys.argv[1])
mods = ["torch", "transformers", "tokenizers", "tiktoken", "accelerate", "openai", "pandas", "matplotlib", "dotenv", "yaml"]
bad = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append(f"{m}: {type(e).__name__}: {e}")
import torch, transformers
where = "venv" if real(torch.__file__).startswith(venv) else "시스템"
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cuda 사용 불가"
print(f"torch {torch.__version__}({where}) · transformers {transformers.__version__} · {gpu}")
if bad:
    print("임포트 실패: " + " / ".join(bad))
    sys.exit(1)
if not torch.cuda.is_available():
    sys.exit(2)
PY
); then
    say "[OK]   임포트  : $out"
else
    say "[실패] 임포트  : $(echo "$out" | tail -2 | tr '\n' ' ')"
fi

# ---------- 7. llama.cpp (week2·week2_3·week3). 볼륨에 한 번 빌드해 두고 재사용 ----------
# b11583 빌드 조건(소스 CMakeLists 기준): cmake 3.18+ · C/C++ 컴파일러 · make · git · nvcc(sm_120은 CUDA 12.8+)
#   libcurl 불필요(LLAMA_CURL은 이 태그에서 폐기·무시) · OpenSSL은 없으면 경고만(llama.cpp 자체 내려받기만 꺼짐 · 모델은 hf로 받음)
#   웹 UI 자산은 빌드 중 HF에서 받음(실패해도 경고만 · 실습은 --no-webui)
# 글로벌 볼륨은 원자적 rename·파일 잠금·하드 링크·권한 비트 미지원(RunPod 문서)
#   → git clone·cmake(임시 파일을 rename)·빌드한 실행 파일(실행 비트)이 볼륨에서 안 될 수 있음
#   → 볼륨 점검(vol_ok)이나 볼륨 빌드가 실패하면 컨테이너 디스크(LLAMA_LOCAL)에 빌드하고
#     결과를 볼륨에 tar 한 파일(LLAMA_PACK)로 남김 → 다음 Pod는 풀기만 함
llama_ok() { local d=${1:-$LLAMA_CPP_DIR}; [ -x "$d/llama-server" ] && "$d/llama-server" --version >/dev/null 2>&1; }
llama_ver() { "$1/llama-server" --version 2>&1 | grep -m1 -i version; }

llama_tools() {   # 빌드 도구 점검. 빠진 것은 root에서 apt-get으로 설치(비대화형) · 그래도 없으면 [실패] 한 줄
    local pkgs=() miss=() t v
    # nvcc: 이미지 ENV PATH에는 있으나 PATH가 짧은 셸(비대화형 ssh 등)에서는 빠짐
    if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then export PATH=/usr/local/cuda/bin:$PATH; fi
    command -v git >/dev/null 2>&1 || pkgs+=(git)
    command -v cmake >/dev/null 2>&1 || pkgs+=(cmake)
    for t in gcc g++ make; do command -v "$t" >/dev/null 2>&1 || { pkgs+=(build-essential); break; }; done
    if [ ${#pkgs[@]} -gt 0 ] && [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null 2>&1; then
        echo "=== apt-get install ${pkgs[*]}"
        DEBIAN_FRONTEND=noninteractive apt-get update -q
        DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends ca-certificates "${pkgs[@]}" \
            && say "[정보] llama   : 빌드 도구 설치(apt-get ${pkgs[*]})"
    fi
    for t in git cmake gcc g++ make nvcc; do command -v "$t" >/dev/null 2>&1 || miss+=("$t"); done
    if [ ${#miss[@]} -gt 0 ]; then
        say "[실패] llama   : 빌드 도구 없음(${miss[*]}) — root에서 apt-get install git cmake build-essential · nvcc는 CUDA devel 이미지 필요"
        return 1
    fi
    v=$(cmake --version | sed -n '1s/^cmake version \([0-9][0-9.]*\).*/\1/p')
    if ! printf '3.18\n%s\n' "$v" | sort -V -C; then
        say "[실패] llama   : cmake ${v:-?} < 3.18(ggml-cuda 최소 버전) — 새 cmake 필요"
        return 1
    fi
    say "[정보] llama   : 빌드 도구 cmake $v · gcc $(gcc -dumpfullversion 2>/dev/null) · nvcc $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
}

build_jobs() {   # 병렬 수 = min(nproc, cgroup CPU 할당, 메모리 2GiB당 1). 컨테이너 nproc는 호스트 CPU 수일 수 있음(-j 과다 → 메모리 부족)
    local n q p m lim use
    n=$(nproc 2>/dev/null) || n=4
    if [ -r /sys/fs/cgroup/cpu.max ]; then read -r q p < /sys/fs/cgroup/cpu.max            # cgroup v2: "<quota> <period>" | "max <period>"
    else q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null); p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null); fi   # v1: 제한 없음 = -1
    if [[ ${q:-} =~ ^[0-9]+$ && ${p:-} =~ ^[1-9][0-9]*$ ]]; then q=$(( (q + p - 1) / p )); [ "$q" -lt "$n" ] && n=$q; fi
    m=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null)                    # KiB
    lim=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null)
    use=$(cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null)
    if [[ ${lim:-} =~ ^[0-9]+$ && ${use:-} =~ ^[0-9]+$ ]] && [ "$lim" -gt "$use" ]; then   # 컨테이너 메모리 한도 - 사용량
        lim=$(( (lim - use) / 1024 ))
        { [[ ${m:-} =~ ^[0-9]+$ ]] && [ "$m" -le "$lim" ]; } || m=$lim
    fi
    if [[ ${m:-} =~ ^[0-9]+$ ]]; then m=$(( m / 2097152 )); [ "$m" -lt "$n" ] && n=$m; fi
    [ "$n" -ge 1 ] 2>/dev/null || n=1
    echo "$n"
}

vol_ok() {   # $1=폴더 → 그 안에서 덮어쓰기 rename · chmod · ELF 실행이 되는지(git·cmake·빌드한 실행 파일·.so에 필요)
    local t="$1/.axlab_probe_$$" rc
    mkdir -p "$1" 2>/dev/null || return 1
    cp /bin/true "$t" 2>/dev/null && : > "$t.x" 2>/dev/null \
        && chmod 755 "$t" 2>/dev/null && mv -f "$t" "$t.x" 2>/dev/null && "$t.x" 2>/dev/null
    rc=$?
    rm -f "$t" "$t".* 2>/dev/null
    return "$rc"
}

llama_build() {   # $1=소스 폴더 → (없으면) git clone → configure → 6개 대상 빌드 → 실행 확인
    local src=$1 bn=${LLAMA_CPP_REF#b} extra=()
    # 얕은 clone은 빌드 번호가 1로 찍힘 → 태그 번호로 지정(--version이 릴리스 바이너리처럼 build 11583)
    [[ $bn =~ ^[0-9]+$ ]] && extra+=("-DLLAMA_BUILD_NUMBER=$bn")
    echo "=== llama.cpp $LLAMA_CPP_REF CUDA 빌드 → $src/build/bin (병렬 $JOBS)"
    # GGML_NATIVE=OFF: 빌드한 Pod CPU 전용 명령(-march=native)을 쓰지 않음 → 사본을 다른 호스트 Pod에서 써도 됨(AVX2 기준)
    { [ -f "$src/CMakeLists.txt" ] \
        || git clone --depth 1 --branch "$LLAMA_CPP_REF" https://github.com/ggml-org/llama.cpp "$src"; } \
    && cmake -S "$src" -B "$src/build" -DGGML_CUDA=ON -DGGML_NATIVE=OFF "${extra[@]}" \
         -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build "$src/build" -j"$JOBS" --target \
         llama-server llama-cli llama-bench llama-quantize llama-perplexity llama-imatrix \
    && llama_ok "$src/build/bin"
}

use_src() {   # $1=쓸 소스 폴더 → LLAMA_CPP_SRC·LLAMA_CPP_DIR을 그쪽으로. 바뀌면 ~/.bashrc 블록을 다시 씀
    [ "$LLAMA_CPP_SRC" = "$1" ] && [ "$LLAMA_CPP_DIR" = "$1/build/bin" ] && return 0
    export LLAMA_CPP_SRC=$1 LLAMA_CPP_DIR=$1/build/bin
    write_bashrc
    say "[정보] 셸 설정 : LLAMA_CPP_SRC·LLAMA_CPP_DIR → $1 (이미 연 터미널은 source ~/.bashrc)"
}

save_pack() {   # 컨테이너 디스크 빌드를 볼륨에 tar 한 파일로(.git·오브젝트 파일 제외). rename 없이 바로 씀
    local t0; t0=$(date +%s)
    if tar -czf "$LLAMA_PACK" -C "$LLAMA_LOCAL" --exclude=.git --exclude=CMakeFiles .; then
        say "[OK]   llama   : 볼륨에 빌드 사본 저장 $LLAMA_PACK ($(du -h "$LLAMA_PACK" | cut -f1) · $(( $(date +%s) - t0 ))초) — 다음 Pod는 풀기만 함"
    else
        rm -f "$LLAMA_PACK"
        say "[경고] llama   : 볼륨에 빌드 사본 저장 실패 — 다음 Pod에서 다시 빌드함"
    fi
}

setup_llama() {   # 순서: 볼륨 빌드 → 컨테이너 디스크 빌드(같은 Pod) → 빌드 사본 풀기(LLAMA_PACKS 순) → 새로 빌드(볼륨 → 안 되면 컨테이너 디스크)
    local t0 fresh pack
    if llama_ok; then
        say "[OK]   llama   : $LLAMA_CPP_DIR ($(llama_ver "$LLAMA_CPP_DIR"))"; return 0
    fi
    if llama_ok "$LLAMA_LOCAL/build/bin"; then
        use_src "$LLAMA_LOCAL"; say "[OK]   llama   : $LLAMA_CPP_DIR ($(llama_ver "$LLAMA_CPP_DIR"))"; return 0
    fi
    # 사본은 $LLAMA_LOCAL(/root/llama.cpp)에서 빌드한 것 → 같은 위치에 풀어야 실행 파일이 .so를 찾음(빌드 경로 RPATH)
    for pack in "${LLAMA_PACKS[@]}"; do
        [ -s "$pack" ] || continue
        t0=$(date +%s); fresh=0; [ -e "$LLAMA_LOCAL" ] || fresh=1
        if mkdir -p "$LLAMA_LOCAL" && tar -xzf "$pack" -C "$LLAMA_LOCAL" && llama_ok "$LLAMA_LOCAL/build/bin"; then
            use_src "$LLAMA_LOCAL"
            say "[OK]   llama   : 빌드 사본 풀기 $(( $(date +%s) - t0 ))초 ($pack) · 빌드 생략 · $LLAMA_CPP_DIR ($(llama_ver "$LLAMA_CPP_DIR"))"; return 0
        fi
        [ "$fresh" = 1 ] && rm -rf "$LLAMA_LOCAL"   # 이번에 만든 폴더만 지움(잘린 tar 등) → 다음 후보 또는 아래 빌드는 git clone부터
        say "[경고] llama   : 빌드 사본 $pack 을 못 씀(잘림·환경 차이) — 다음 후보 확인 · 없으면 다시 빌드"
    done
    llama_tools || return 1
    JOBS=${AXLAB_BUILD_JOBS:-$(build_jobs)}
    LINES+=("[진행 중] llama.cpp 빌드 중(처음 한 번 · 수십 분 걸릴 수 있음) — venv는 이미 쓸 수 있음"); write_status "llama.cpp 빌드 중"; unset 'LINES[-1]'
    t0=$(date +%s)
    if vol_ok "$(dirname "$LLAMA_CPP_SRC")"; then
        if llama_build "$LLAMA_CPP_SRC"; then
            use_src "$LLAMA_CPP_SRC"; say "[OK]   llama   : 빌드 $(( ($(date +%s) - t0) / 60 ))분(병렬 $JOBS) · $LLAMA_CPP_DIR"
            [ "$LLAMA_CPP_SRC" = "$LLAMA_LOCAL" ] && save_pack   # LLAMA_CPP_SRC를 컨테이너 디스크로 지정한 경우도 사본을 남김
            return 0
        fi
        say "[경고] llama   : $LLAMA_CPP_SRC 빌드 실패 — 컨테이너 디스크 $LLAMA_LOCAL 에 다시 빌드"
    else
        say "[정보] llama   : $(dirname "$LLAMA_CPP_SRC") 의 rename·실행 점검 실패(글로벌 볼륨 등) — 컨테이너 디스크 $LLAMA_LOCAL 에 빌드"
    fi
    if [ "$LLAMA_LOCAL" != "$LLAMA_CPP_SRC" ] && llama_build "$LLAMA_LOCAL"; then
        use_src "$LLAMA_LOCAL"
        say "[OK]   llama   : 빌드 $(( ($(date +%s) - t0) / 60 ))분(병렬 $JOBS) · $LLAMA_CPP_DIR"
        save_pack
        return 0
    fi
    say "[실패] llama.cpp 빌드 실패 — /workspace/pod_setup.log 확인 (week2·week2_3·week3 실습만 영향)"
    return 1
}

if [ "$DO_LLAMA" = 0 ]; then
    say "[정보] llama   : 건너뜀(--no-llama)"
else
    setup_llama
fi
if [ "$DO_LLAMA" = 1 ]; then
    [ -f "$LLAMA_CPP_SRC/convert_hf_to_gguf.py" ] && say "[OK]   convert : $LLAMA_CPP_SRC/convert_hf_to_gguf.py" \
        || say "[실패] $LLAMA_CPP_SRC/convert_hf_to_gguf.py 없음 — week3 ex05(양자화)가 실패함"
fi

say "[정보] 볼륨 여유 $(df -h --output=avail /workspace 2>/dev/null | tail -1 | tr -d ' ') · 컨테이너 디스크 여유 $(df -h --output=avail / 2>/dev/null | tail -1 | tr -d ' ') · 전체 $(( $(date +%s) - T_ALL ))초"
if printf '%s\n' "${LINES[@]}" | grep -q '^\[실패\]'; then write_status "실패 항목 있음"; exit 1; fi
write_status "완료"
