"""ex00_env_check.py — 수업 4 환경 점검 (M4 양자화, M5 서빙 엔진 실습 전에 실행)

- 대응: README_LINUX.md 3절 '환경 점검' (채울 코드 없음, 실행만)
- 점검 항목
  - 항목마다 [OK], [안내], [경고], [실패] 한 줄
  - '→' 뒤가 조치
    ① 파이썬, 패키지: requests, matplotlib, huggingface_hub, axlab_common, serving_utils
    ② GPU: 이름, 전체 메모리, 사용 중 메모리, 드라이버 (nvidia-smi)
    ③ llama.cpp: 실행 파일 5개, llama-server --version, convert_hf_to_gguf.py
    ④ 포트: 9500, 9510, 9520, 9550이 비어 있는지
       (실습 포트는 모두 9500~9600 범위, 8000, 8501, 8888은 Pod 템플릿의 HTTP 서비스 포트이고 8001, 8081은 Pod 기본 프로그램이 써서 쓰지 않음)
    ⑤ 실습 데이터: data/calib_en.txt, data/wiki_test.txt
    ⑥ 모델: 실습 모델 4개가 HF 캐시에 있는지 (받지 않고 확인만), HF 캐시 위치
    ⑦ 디스크: 컨테이너 디스크 여유, M4 작업 폴더(work) 위치의 쓰기 방식
    ⑧ vLLM: 전용 venv의 실행 파일 (없어도 실패가 아님, vLLM 없이 되는 실습을 안내)
- 판정
  - [실패]가 하나라도 있으면 "PASS": false
  - [경고], [안내]는 통과에 영향 없음
  - 실패가 있어도 멈추지 않고 끝까지 점검

- 기호
    VRAM: GPU 메모리
    MiB: 2^20바이트
    GB: 10^9바이트
    HF: Hugging Face(모델 저장소 사이트)
    HF 캐시: 받은 모델을 보관해 두고 다시 쓰는 폴더
    GGUF: llama.cpp 모델 파일 형식
    venv: 파이썬 가상환경
    pyc: 공용 venv의 python 단축 명령
    포트: 서버가 요청을 받는 번호
    mmap: 파일을 메모리에 바로 이어 읽는 방식
    vLLM: GPU 서빙 엔진
    Pod: RunPod의 개인 GPU 서버
    컨테이너 디스크: Pod를 끄면 지워지는 디스크(/root)
    볼륨: Pod를 꺼도 남는 디스크(/workspace)
실행: pyc ex00_env_check.py
산출: 화면 출력 (마지막 줄이 [PASS] ex00 이면 통과)
"""

import importlib
import json
import mmap
import os
import platform
import shutil
import socket
import subprocess
import sys

# 모델 캐시는 컨테이너 디스크(/root/hf)에 둠: 받는 곳(tools_fetch)과 읽는 곳(실습)이 같은 폴더를 보게 함
# HF_HOME이 없거나 볼륨(/workspace) 아래면 /root/hf로 바꿈 (huggingface_hub를 불러오기 전에 정해야 함)
if os.name == "posix" and os.access("/root", os.W_OK):   # RunPod(root 계정)일 때만
    home_on_volume = os.environ.get("HF_HOME", "/workspace").startswith("/workspace")   # 없을 때도 바꿈
    hub_on_volume = os.environ.get("HF_HUB_CACHE", "").startswith("/workspace")
    if home_on_volume or hub_on_volume:
        os.environ["HF_HOME"] = os.environ.get("AXLAB_HF_HOME", "/root/hf")
        os.environ["HF_HUB_CACHE"] = os.path.join(os.environ["HF_HOME"], "hub")

HERE = os.path.dirname(os.path.abspath(__file__))    # 이 파일이 있는 폴더(week4)
POD_SETUP = "bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh"   # 준비 스크립트 실행 명령
PACKAGES = ["requests", "matplotlib", "huggingface_hub", "axlab_common", "serving_utils"]
VRAM_MIN_MIB = 20000        # 설계 기준(24GB급 GPU)의 아래 한계
GPU_BUSY_MIB = 1000         # 시작 전에 이보다 많이 쓰고 있으면 남은 서버를 의심
LLAMA_TOOLS = ["llama-server", "llama-quantize", "llama-imatrix", "llama-perplexity",
               "llama-bench"]
# 실습이 쓰는 포트
#   use: 쓰는 곳
#   stop: 켜 둔 서버를 끄는 명령(실습이 켜고 끄는 포트는 "")
#   note: 사용 중일 때 덧붙일 말
PORTS = [
    {"port": 9500, "use": "vLLM 서버, M5 ex01, ex02 --base-url",
     "stop": "bash stop_server.sh vllm", "note": ""},
    {"port": 9510, "use": "llama-server, M5 ex03", "stop": "", "note": ""},
    {"port": 9520, "use": "llama-server, M5 ex06_prefix_cache", "stop": "", "note": ""},
    {"port": 9550, "use": "llama-server, M4 ex05_quant_kld, M5 ex02 --launch-llama", "stop": "",
     "note": "M4 ex05_quant_kld는 빈 포트로 자동 이동, M5 ex02 --launch-llama는 실행 불가"},
]
DATA_FILES = ["calib_en.txt", "wiki_test.txt"]       # data 폴더의 M4 실습 데이터
VLLM_VENV_DEFAULT = "/root/venvs/vllm"               # setup_vllm.sh가 vLLM을 설치하는 venv
VLLM_LOGS = ["/workspace/setup_vllm.log", "/root/setup_vllm.log"]   # 설치 로그(볼륨, 대체 위치)
VLLM_NEED_GB = 15.0         # setup_vllm.sh가 설치 전에 요구하는 디스크 여유
WORK_NEED_GB = 6.9          # M4 work 폴더: GGUF 6종 4.35 + base.kld 2.53 (--chunks 20 기준)
# 실습 모델 목록
# tools_fetch.py의 MODELS와 같은 내용 → 고치면 두 파일 모두 고칠 것
#   repo: HF 저장소 이름
#   gb: 받는 크기(GB)
#   use: 쓰는 실습
#   check: 캐시에 있는지 확인할 파일들
#   required: 없으면 [실패]로 볼 모델이면 True, vLLM 서버만 쓰는 모델은 False(없으면 [경고])
MODELS = [
    {
        "repo": "Qwen/Qwen3.5-0.8B",
        "gb": 1.77,
        "use": "M4 ex05_quant_kld",
        "required": True,
        "check": ["config.json", "tokenizer.json", "tokenizer_config.json",
                  "model.safetensors.index.json",
                  "model.safetensors-00001-of-00001.safetensors"],
    },
    {
        "repo": "Qwen/Qwen3-8B-GGUF",
        "gb": 5.03,
        "use": "M5 ex02, ex03, ex06_prefix_cache",
        "required": True,
        "check": ["Qwen3-8B-Q4_K_M.gguf"],
    },
    {
        "repo": "Qwen/Qwen3-0.6B-GGUF",
        "gb": 0.64,
        "use": "M5 ex03",
        "required": True,
        "check": ["Qwen3-0.6B-Q8_0.gguf"],
    },
    {
        "repo": "Qwen/Qwen3-4B-Instruct-2507",
        "gb": 8.06,
        "use": "M5 ex01, ex02의 vLLM 서버",
        "required": False,
        "check": ["config.json", "tokenizer.json", "tokenizer_config.json",
                  "model.safetensors.index.json",
                  "model-00001-of-00003.safetensors",
                  "model-00002-of-00003.safetensors",
                  "model-00003-of-00003.safetensors"],
    },
]
LABELS = {"OK": "[OK]  ", "안내": "[안내]", "경고": "[경고]", "실패": "[실패]"}   # 줄 맨 앞 표시
# 점검하면서 모으는 값: OK 개수, 경고 줄, 실패 줄, 아직 받지 않은 모델 크기 합, HF 캐시 위치
STATE = {"ok": 0, "warn": [], "fail": [], "need_models_gb": 0.0, "hf_cache": ""}


# ---------- 공통 도구 ----------
def setup_output():
    """화면 출력을 UTF-8로 맞춤(어떤 터미널 설정에서도 한글이 깨지거나 멈추지 않게).

    입력: 없음
    반환: 없음
    """
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, "reconfigure"):      # 인코딩을 바꿀 수 있는 출력일 때만
            stream.reconfigure(encoding="utf-8", line_buffering=True)


def report(level, name, text):
    """점검 결과 한 줄을 화면에 내고, 요약에 쓸 기록을 남김.

    입력
      level: "OK", "안내", "경고", "실패" 중 하나
      name: 항목 이름
      text: 결과와 조치
    반환: 없음
    """
    label = LABELS[level]
    print(f"{label} {name} : {text}", flush=True)
    if level == "OK":
        STATE["ok"] = STATE["ok"] + 1
    if level == "경고":
        STATE["warn"].append(name + " : " + text)
    if level == "실패":
        STATE["fail"].append(name + " : " + text)


def load_module(name):
    """이름으로 모듈을 불러옴(import 문과 같은 일), 실패해도 멈추지 않음.

    입력: name: 모듈 이름(예: "requests")
    반환: 결과 dict
      module(불러온 모듈, 실패하면 None)
      error(실패 이유, 성공이면 "")
    """
    try:
        module = importlib.import_module(name)
    except Exception as error:   # 패키지 없음, 불러오는 중 오류 → 멈추지 않고 이유만 남김
        reason = type(error).__name__ + " " + str(error)
        return {"module": None, "error": reason[:150]}
    return {"module": module, "error": ""}


def run_command(command, timeout=60):
    """바깥 프로그램을 실행하고 그 프로그램이 화면에 낸 글을 받음, 실행하지 못해도 멈추지 않음.

    입력
      command: 명령 리스트(프로그램 + 옵션들)
      timeout: 기다릴 최대 시간(초)
    반환: 결과 dict
      ok(종료 코드가 0이면 True)
      output(프로그램이 낸 글)
      error(실행 실패 이유)
    """
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError) as error:   # 프로그램 없음, 시간 초과
        return {"ok": False, "output": "", "error": type(error).__name__}
    output = result.stdout + result.stderr
    return {"ok": result.returncode == 0, "output": output, "error": ""}


def path_or_empty(finder):
    """경로를 찾아 주는 함수를 대신 불러 줌, 그 함수가 못 찾으면 빈 문자열을 돌려줌.

    입력: finder: 인자 없이 부르면 경로(문자열)를 돌려주는 함수 (예: axlab_common.llama_dir)
    반환
      경로(문자열)
      못 찾으면 ""
    """
    try:
        return finder()
    except FileNotFoundError:   # 도우미 모듈이 '못 찾음'을 알리는 오류 → 빈 문자열로 바꿈
        return ""


def port_in_use(port):
    """127.0.0.1의 포트를 이미 다른 프로그램이 쓰고 있는지 확인.

    입력: port: 포트 번호
    반환: True(사용 중) / False(비어 있음)
    """
    connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    connection.settimeout(0.5)
    code = connection.connect_ex(("127.0.0.1", port))   # 0이면 접속 성공 = 누군가 쓰는 중
    connection.close()
    return code == 0


def disk_info(path):
    """path가 있는 디스크의 여유 공간과 장치 번호.

    입력: path: 폴더 경로(아직 없는 폴더면 이미 있는 상위 폴더를 기준으로 봄)
    반환: 결과 dict
      folder(기준으로 본 폴더)
      free_gb(여유 GB)
      device(디스크를 구분하는 번호)
    """
    current = path
    while not os.path.exists(current):      # 예: 처음 받기 전의 HF 캐시, 처음 실행 전의 work
        parent = os.path.dirname(current)
        if parent == current:               # 더 올라갈 상위 폴더가 없음
            break
        current = parent
    usage = shutil.disk_usage(current)      # 전체, 사용, 여유 바이트
    status = os.stat(current)
    return {"folder": current, "free_gb": usage.free / 10 ** 9, "device": status.st_dev}


def probe_write_back(folder):
    """폴더에 작은 임시 파일을 만들어 '되돌아가 덮어쓰기'와 'mmap 읽기'가 되는지 보고 지움.

    입력: folder: 점검할 폴더(이미 있는 폴더)
    반환
      되면 "ok"
      안 되면 이유(문자열)
    - llama-quantize는 GGUF를 다 쓴 뒤 파일 맨 앞으로 돌아가 머리말을 다시 씀
    - llama.cpp는 GGUF를 mmap으로 읽음 → 둘 중 하나라도 안 되는 디스크에서는 M4 실습이 멈춤
    """
    path = os.path.join(folder, ".axlab_probe_" + str(os.getpid()))   # 임시 파일(프로세스 번호 붙임)
    outcome = "ok"
    try:
        with open(path, "wb") as f:
            f.write(b"00000000")    # 8바이트를 쓰고
            f.seek(0)               # 파일 맨 앞으로 돌아가
            f.write(b"GGUF")        # 4바이트를 덮어씀
        with open(path, "rb") as f:
            mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)   # 파일 전체를 mmap으로 엶
            head = mapped[0:4]      # 슬라이스 [0:4] = 앞 4바이트
            mapped.close()
        if head != b"GGUF":
            outcome = "덮어쓴 내용이 반영되지 않음"
    except (OSError, ValueError) as error:   # 쓰기, 되돌아가기, mmap을 지원하지 않는 디스크
        outcome = type(error).__name__ + " " + str(error)[:120]
    if os.path.exists(path):
        os.remove(path)
    return outcome


def last_line(path):
    """글 파일의 마지막 줄(빈 줄은 건너뜀).

    입력: path: 파일 경로
    반환
      마지막 줄(문자열)
      파일이 없거나 비어 있으면 ""
    """
    if not os.path.isfile(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    last = ""
    for line in text.split("\n"):
        stripped = line.strip()     # 앞뒤 빈칸을 뗀 줄
        if stripped != "":
            last = stripped
    return last


def vllm_path():
    """vLLM 실행 파일이 있어야 할 경로.

    입력: 없음
    반환: 경로(문자열) — 환경 변수 VLLM_VENV(없으면 /root/venvs/vllm)의 bin/vllm
    """
    venv = os.environ.get("VLLM_VENV", "")
    if venv == "":
        venv = VLLM_VENV_DEFAULT
    return os.path.join(venv, "bin", "vllm")


def work_folder(modules):
    """M4 실습(ex05_quant_kld)이 GGUF를 만드는 작업 폴더.

    입력: modules: 불러온 모듈 dict
    반환: 폴더 경로(문자열)
      axlab_common.WORK
      그 모듈이 없으면 같은 규칙으로 직접 정함
    """
    ax = modules["axlab_common"]
    if ax is not None:
        return ax.WORK
    work = os.environ.get("AXLAB_WORK", "")
    if work != "":
        return os.path.normpath(work)
    if os.name == "posix" and os.access("/root", os.W_OK):   # RunPod(Linux): 컨테이너 디스크
        return "/root/work"
    return os.path.join(HERE, "work")


# ---------- 점검 ①~⑧ ----------
def setup_modules():
    """① 패키지 5개를 불러와 dict로 모음, 못 불러온 것은 [실패]로 알림.

    입력: 없음
    반환: 모듈 dict(이름 → 불러온 모듈, 실패한 것은 None)
    """
    modules = {}
    loaded = []
    for name in PACKAGES:
        result = load_module(name)
        module = result["module"]
        modules[name] = module
        if module is None:
            text = f"{name} 불러오기 실패, {result['error']}"
            text = text + " → pyc ex00_env_check.py 로 실행했는지 확인"
            text = text + f", 그래도 실패하면 {POD_SETUP} 다시 실행"
            report("실패", "패키지", text)
            continue
        version = getattr(module, "__version__", "")    # 버전 글자(없는 모듈은 "")
        if version == "":
            loaded.append(name)
        else:
            loaded.append(name + " " + version)
    if len(loaded) == len(PACKAGES):
        report("OK", "패키지", ", ".join(loaded))
    return modules


def check_python(modules):
    """① 파이썬 버전과 실행 파일 위치 (입력: modules: 쓰지 않음 / 반환: 없음)."""
    version = platform.python_version()
    major = sys.version_info[0]
    minor = sys.version_info[1]
    text = f"{version}, {sys.executable}"
    if major == 3 and (minor == 11 or minor == 12):
        report("OK", "파이썬", text)
    else:
        text = text + " → 공용 venv 기준은 3.11~3.12, pyc ex00_env_check.py 로 실행했는지 확인"
        report("경고", "파이썬", text)


def check_gpu(modules):
    """② GPU 이름, 전체 메모리, 사용 중 메모리, 드라이버 (입력: modules: 쓰지 않음 / 반환: 없음)."""
    command = ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
               "--format=csv,noheader,nounits"]
    result = run_command(command, 30)
    if not result["ok"]:
        report("실패", "GPU", "nvidia-smi 실행 실패 → GPU Pod인지 확인, 강사에게 알림")
        return
    text = result["output"].strip()
    lines = text.split("\n")
    parts = lines[0].split(",")     # 첫 GPU 줄 예: NVIDIA A40, 46068, 3, 595.91.07
    if len(parts) < 4:
        report("실패", "GPU", "nvidia-smi 출력을 읽지 못함, " + lines[0][:80])
        return
    name = parts[0].strip()
    total_text = parts[1].strip()
    used_text = parts[2].strip()
    driver = parts[3].strip()
    if not total_text.isdigit() or not used_text.isdigit():   # 숫자 글자가 아니면 읽지 못한 것
        report("실패", "GPU", "nvidia-smi 출력을 읽지 못함, " + lines[0][:80])
        return
    total = int(total_text)
    used = int(used_text)
    # {total:,} = 천 단위 쉼표를 넣어 표시 (46068 → 46,068)
    report("OK", "GPU", f"{name}, 전체 {total:,} MiB, 사용 중 {used:,} MiB, 드라이버 {driver}")
    if total < VRAM_MIN_MIB:
        text = f"GPU 메모리 {total:,} MiB < {VRAM_MIN_MIB:,} MiB (설계 기준 24GB급보다 작음)"
        text = text + " → 메모리 부족 오류가 나면 강사에게 알림"
        report("경고", "GPU", text)
    if used > GPU_BUSY_MIB:
        text = f"시작 전인데 GPU 메모리 {used:,} MiB 사용 중 → 남은 서버 정리"
        text = text + ": pkill -f llama-server, bash stop_server.sh vllm → nvidia-smi 로 확인"
        report("경고", "GPU", text)


def check_llama_tools(modules):
    """③ llama.cpp 실행 파일 5개와 llama-server --version (입력: modules / 반환: 없음)."""
    ax = modules["axlab_common"]
    if ax is None:
        report("실패", "llama.cpp", "axlab_common을 불러오지 못해 점검 생략 → '패키지' 줄부터 해결")
        return
    llama_dir = path_or_empty(ax.llama_dir)     # 괄호 없이 함수 자체를 넘김 → path_or_empty가 부름
    if llama_dir == "":
        text = f"실행 파일 폴더를 찾지 못함 → {POD_SETUP} 다시 실행 → source ~/.bashrc"
        report("실패", "llama.cpp", text)
        return
    missing = []
    for tool in LLAMA_TOOLS:
        path = os.path.join(llama_dir, tool + ax.EXE)
        if not os.path.isfile(path):
            missing.append(tool)
    if len(missing) > 0:
        names = ", ".join(missing)
        text = f"실행 파일 없음, {names}, 찾은 폴더 {llama_dir} → {POD_SETUP} 다시 실행"
        report("실패", "llama.cpp", text)
        return
    server = os.path.join(llama_dir, "llama-server" + ax.EXE)
    result = run_command([server, "--version"])
    version = ""
    lines = result["output"].split("\n")
    for line in lines:      # 앞에 GPU 장치 줄이 올 수 있어 version으로 시작하는 줄을 찾음
        if line.startswith("version"):
            version = line.strip()
            break
    if not result["ok"] or version == "":
        text = f"llama-server --version 실행 실패, {server} → {POD_SETUP} 다시 실행"
        report("실패", "llama.cpp", text)
        return
    count = len(LLAMA_TOOLS)
    report("OK", "llama.cpp", f"{llama_dir}, 실행 파일 {count}개, {version}")


def check_convert(modules):
    """③ M4 실습이 쓰는 변환 스크립트 convert_hf_to_gguf.py (입력: modules / 반환: 없음)."""
    ax = modules["axlab_common"]
    if ax is None:
        report("실패", "convert", "axlab_common을 불러오지 못해 점검 생략 → '패키지' 줄부터 해결")
        return
    source = path_or_empty(ax.llama_src)
    script = ""
    if source != "":
        script = os.path.join(source, "convert_hf_to_gguf.py")
    if script != "" and os.path.isfile(script):
        report("OK", "convert", script)
        return
    text = "convert_hf_to_gguf.py 없음 → M4 ex05_quant_kld 의 --stage build 불가"
    text = text + f", {POD_SETUP} 다시 실행 → cat /workspace/setup_status.txt 의 convert 줄 확인"
    report("실패", "convert", text)


def check_llama_server(modules):
    """③ M5 실습(ex02, ex03, ex06_prefix_cache)이 켜는 llama-server (입력: modules / 반환: 없음)."""
    su = modules["serving_utils"]
    if su is None:
        text = "serving_utils를 불러오지 못해 점검 생략 → '패키지' 줄부터 해결"
        report("실패", "llama-server", text)
        return
    server = path_or_empty(su.find_llama_server)
    if server == "":
        text = f"M5 실습이 켤 llama-server를 찾지 못함 → {POD_SETUP} 다시 실행 → source ~/.bashrc"
        report("실패", "llama-server", text)
        return
    report("OK", "llama-server", f"M5 실습이 켜는 실행 파일, {server}")


def check_ports(modules):
    """④ 실습이 쓰는 포트 4개가 비어 있는지, 사용 중이면 누가 쓰는지 (입력: modules / 반환: 없음)."""
    ax = modules["axlab_common"]
    names = []
    busy = []
    for item in PORTS:
        names.append(str(item["port"]))
        if port_in_use(item["port"]):
            busy.append(item)
    if len(busy) == 0:
        report("OK", "포트", ", ".join(names) + " 비어 있음")
        return
    for item in busy:
        port = item["port"]
        leftover = False        # 남은 llama-server가 쓰는 중인지
        if ax is not None:
            leftover = ax.is_llama_server(port)     # /health 응답이 llama-server의 것이면 True
        text = f"{port} 사용 중, 쓰는 곳: {item['use']}"
        if leftover:
            text = text + ", 남은 llama-server → pkill -f llama-server 후 nvidia-smi 로 확인"
        else:
            text = text + ", llama-server가 아닌 프로그램 →"
            if item["stop"] != "":
                text = text + f" 켜 둔 서버면 {item['stop']}, 아니면"
            text = text + f" ss -ltnp | grep :{port} 로 확인하고 강사에게 알림"
        if item["note"] != "":
            text = text + ", " + item["note"]
        report("실패", "포트", text)


def check_data(modules):
    """⑤ M4 실습 데이터 2개 (입력: modules: 쓰지 않음 / 반환: 없음)."""
    missing = []
    for name in DATA_FILES:
        path = os.path.join(HERE, "data", name)
        if not os.path.isfile(path):
            missing.append("data/" + name)
    if len(missing) == 0:
        report("OK", "데이터", "data/" + ", data/".join(DATA_FILES))
        return
    names = ", ".join(missing)
    text = f"{names} 없음 → 교재 zip을 /workspace/ax_courses 에 다시 풀 것, README_LINUX.md 0절"
    report("실패", "데이터", text)


def check_one_model(hub, model):
    """모델 한 개의 파일이 HF 캐시에 모두 있는지 확인하고 한 줄로 알림.

    입력
      hub: huggingface_hub 모듈
      model: MODELS의 모델 한 개
    반환: 없음 (캐시에 없는 모델의 크기는 STATE["need_models_gb"]에 더함)
    """
    repo = model["repo"]
    missing = []
    for name in model["check"]:
        found = hub.try_to_load_from_cache(repo, name)    # 캐시에 있으면 파일 경로(문자열)
        if not isinstance(found, str):                    # 문자열이 아니면 캐시에 없음
            missing.append(name)
    size_gb = model["gb"]
    # {size_gb:.2f} = 소수 둘째 자리까지 표시
    detail = f"{repo}, {size_gb:.2f} GB, {model['use']}"
    if len(missing) == 0:
        report("OK", "모델", detail)
        return
    STATE["need_models_gb"] = STATE["need_models_gb"] + size_gb
    count = len(missing)
    total = len(model["check"])
    if count == total:
        text = f"{detail}, HF 캐시에 없음 → pyc tools_fetch.py"
    else:               # 일부만 있음 = 받다가 끊긴 상태 → 다시 실행하면 이어서 받음
        text = f"{detail}, 확인 파일 {total}개 중 {count}개 없음 → pyc tools_fetch.py"
    if model["required"]:
        report("실패", "모델", text)
    else:
        text = text + ", vLLM 없이 진행하면 필요 없음"
        report("경고", "모델", text)


def check_models(modules):
    """⑥ HF 캐시 위치와 실습 모델 4개 (받지 않고 확인만) (입력: modules / 반환: 없음)."""
    hub = modules["huggingface_hub"]
    loaded = load_module("huggingface_hub.constants")   # HF 캐시 위치가 적힌 모듈
    constants = loaded["module"]
    if hub is None or constants is None:
        text = "huggingface_hub를 불러오지 못해 점검 생략 → '패키지' 줄부터 해결"
        report("실패", "모델", text)
        return
    cache = constants.HF_HUB_CACHE      # RunPod: /root/hf/hub
    STATE["hf_cache"] = cache
    if cache.startswith("/workspace"):  # 볼륨은 파일 잠금, rename이 안 될 수 있음
        text = f"{cache} → 볼륨(/workspace)에서는 모델 받기가 실패할 수 있음"
        text = text + ", source ~/.bashrc 후 echo $HF_HOME 이 /root/hf 인지 확인"
        report("경고", "HF 캐시", text)
    else:
        report("OK", "HF 캐시", cache)
    for model in MODELS:
        check_one_model(hub, model)


def check_disk(modules):
    """⑦ 디스크 여유: HF 캐시가 있는 디스크와 M4 작업 폴더가 있는 디스크 (입력: modules / 반환: 없음)."""
    cache = STATE["hf_cache"]
    if cache == "":
        report("안내", "디스크", "HF 캐시 위치를 몰라 점검 생략 → df -h /root 로 직접 확인")
        return
    work = work_folder(modules)
    need_models = STATE["need_models_gb"]       # 아직 받지 않은 모델
    need_vllm = 0.0
    if not os.path.isfile(vllm_path()):         # vLLM이 아직 없으면 설치에 필요한 여유
        need_vllm = VLLM_NEED_GB
    need_work = 0.0
    if not os.path.exists(os.path.join(work, "base.kld")):   # M4 측정을 아직 하지 않았으면
        need_work = WORK_NEED_GB
    cache_disk = disk_info(cache)
    work_disk = disk_info(work)
    same_disk = cache_disk["device"] == work_disk["device"]   # Pod 기본: 둘 다 /root(컨테이너 디스크)
    need = need_models + need_vllm
    # {x:.1f} = 소수 첫째 자리까지
    # {x:,.1f} = 천 단위 쉼표도 함께
    # {x:.0f} = 소수 없이
    parts = f"받을 모델 {need_models:.1f} + vLLM 설치 {need_vllm:.0f}"
    if same_disk:                               # 같은 디스크면 M4 작업 파일 몫도 합쳐서 봄
        need = need + need_work
        parts = parts + f" + M4 작업 파일 {need_work:.1f}"
    free = cache_disk["free_gb"]
    text = f"{cache_disk['folder']}, 여유 {free:,.1f} GB, 더 필요한 양 {need:.1f} GB ({parts})"
    if free >= need:
        report("OK", "디스크", text)
    else:
        text = text + " → df -h /root 확인, 강사에게 알림(Container Disk 확장)"
        text = text + ", vLLM 설치가 진행 중이면 끝난 뒤 다시 점검"
        report("경고", "디스크", text)
    if same_disk:
        return
    free = work_disk["free_gb"]
    text = f"{work}, 여유 {free:,.1f} GB, 더 필요한 양 {need_work:.1f} GB (M4 작업 파일)"
    if free >= need_work:
        report("OK", "디스크", text)
    else:
        text = text + " → 안 쓰는 파일 정리 또는 강사에게 알림"
        report("경고", "디스크", text)


def check_work(modules):
    """⑦ M4 작업 폴더 위치의 쓰기 방식(되돌아가 덮어쓰기, mmap 읽기) 점검 (입력: modules / 반환: 없음)."""
    work = work_folder(modules)
    info = disk_info(work)      # work 폴더가 아직 없으면 이미 있는 상위 폴더에서 점검
    outcome = probe_write_back(info["folder"])
    if outcome == "ok":
        report("OK", "작업 폴더", f"{work}, 되돌아가 덮어쓰기, mmap 읽기 가능")
        return
    text = f"{work} 위치에서 GGUF를 만들 수 없음, {outcome}"
    if work.startswith("/root"):
        text = text + " → 강사에게 알림"
    else:
        text = text + " → unset AXLAB_WORK 로 기본 위치(/root/work)로 되돌린 뒤 다시 점검"
    report("실패", "작업 폴더", text)


def check_vllm(modules):
    """⑧ vLLM 실행 파일, 없으면 [안내]로 알림(실패로 세지 않음) (입력: modules: 쓰지 않음 / 반환: 없음)."""
    path = vllm_path()
    candidates = []                 # 설치 로그가 있을 수 있는 곳
    env_log = os.environ.get("VLLM_SETUP_LOG", "")
    if env_log != "":               # 환경 변수로 로그 위치를 바꿨으면 그곳부터 봄
        candidates.append(env_log)
    for candidate in VLLM_LOGS:
        candidates.append(candidate)
    log_line = ""
    log_path = candidates[0]
    for candidate in candidates:    # 설치 로그의 마지막 줄 = [성공] 또는 [실패] 한 줄
        if log_line == "":
            log_line = last_line(candidate)
            if log_line != "":
                log_path = candidate
    if os.path.isfile(path):
        report("OK", "vLLM", path)
    else:
        text = f"없음, {path} → 설치: bash setup_vllm.sh --bg"
        text = text + f", 끝 확인: tail -n 1 {log_path} 가 [성공]"
        report("안내", "vLLM", text)
        text = "M4 ex05_quant_kld 전부, M5 ex01 --dry-run, ex02 --launch-llama"
        text = text + ", ex03, ex04, ex06_prefix_cache"
        report("안내", "vLLM 없이 되는 실습", text)
        text = "M5 ex01 실제 실행, ex02 --base-url"
        text = text + " → 설치가 [실패]로 끝나면 강사에게 알리고 위 실습부터 진행"
        report("안내", "vLLM이 필요한 실습", text)
    if log_line != "":
        report("안내", "vLLM 설치 로그 마지막 줄", log_line[:160])


def run_check(name, check, modules):
    """점검 함수 하나를 부름, 예상하지 못한 오류가 나도 멈추지 않고 [실패] 한 줄로 바꿈.

    입력
      name: 항목 이름
      check: 점검 함수(괄호 없이 넘김)
      modules: 불러온 모듈 dict
    반환: 없음
    """
    try:
        check(modules)
    except Exception as error:   # 예상하지 못한 오류 → 화면에 알리고 다음 항목을 계속 점검
        reason = type(error).__name__ + " " + str(error)
        text = f"점검 중 오류, {reason[:150]} → 강사에게 이 줄을 보여 줄 것"
        report("실패", name, text)


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그, 시각화
#   debug_: 검증
#   log_: 화면 출력
#   viz_: 그래프
def main():
    """실행 순서: 출력 준비 → 패키지 → 항목별 점검 → 요약 → 종료 코드 (입력: 없음 / 반환: 없음)."""
    setup_output()
    print("== 수업 4 환경 점검 (M4 양자화, M5 서빙 엔진)", flush=True)
    run_check("파이썬", check_python, None)     # 패키지를 불러오기 전에 파이썬부터 확인
    modules = setup_modules()
    run_env_check(modules)
    passed = log_summary()
    debug_exit_code(passed)


def run_env_check(modules):
    """항목별 점검을 차례로 실행 (입력: modules: 불러온 모듈 dict / 반환: 없음)."""
    run_check("GPU", check_gpu, modules)
    run_check("llama.cpp", check_llama_tools, modules)
    run_check("convert", check_convert, modules)
    run_check("llama-server", check_llama_server, modules)
    run_check("포트", check_ports, modules)
    run_check("데이터", check_data, modules)
    run_check("모델", check_models, modules)
    run_check("디스크", check_disk, modules)
    run_check("작업 폴더", check_work, modules)
    run_check("vLLM", check_vllm, modules)


def log_summary():
    """요약(OK 개수, 경고, 실패, PASS)을 json 형식으로 출력 (입력: 없음 / 반환: 통과면 True)."""
    passed = len(STATE["fail"]) == 0    # 실패 항목이 없으면 통과
    summary = {"ok": STATE["ok"], "warn": STATE["warn"], "fail": STATE["fail"], "PASS": passed}
    print("== 요약", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if passed:
        print("[PASS] ex00 → 실습 시작: README_LINUX.md 4절 '실행 순서'", flush=True)
    else:
        count = len(STATE["fail"])
        text = f"[FAIL] ex00, 실패 {count}건 → [실패] 줄의 '→' 뒤 조치를 한 뒤 다시 실행"
        print(text + ": pyc ex00_env_check.py", flush=True)
        print("       해결되지 않으면 강사에게 이 화면을 보여 줄 것", flush=True)
    return passed


def debug_exit_code(passed):
    """통과면 0, 실패면 1로 종료 (입력: passed: 통과 여부 / 반환: 없음)."""
    exit_code = 1
    if passed:      # 통과면 0 (셸에서 성공)
        exit_code = 0
    sys.exit(exit_code)


# 이 파일을 직접 실행했을 때만 main()을 부름 (다른 파일에서 import하면 실행하지 않음)
if __name__ == "__main__":
    main()
