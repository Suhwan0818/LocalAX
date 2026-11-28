"""ex00_env_check.py — 수업 7 환경 점검 (M12 에이전트 하네스 III, M13 파인튜닝, M14 증류와 선호학습 실습 전에 실행)

- 대응: README_LINUX.md 3절 '환경 점검' (TODO 없음, 실행만)
- 점검 항목
  - 항목마다 [OK], [안내], [경고], [실패] 한 줄
  - '→' 뒤가 조치
    ① 파이썬, 패키지: 학습 패키지(torch, transformers, peft, trl, datasets, bitsandbytes)와 도우미 모듈 6개
    ② GPU: 이름, 전체 메모리, 사용 중 메모리, 드라이버 (nvidia-smi)
    ③ llama-server: 실행 파일 위치, llama-server --version
    ④ 변환 스크립트: llama.cpp 소스의 convert_hf_to_gguf.py, convert_lora_to_gguf.py
    ⑤ 포트: 9540, 9541이 비어 있는지
       (실습 포트는 모두 9500~9600 범위, 8000, 8501, 8888은 Pod 템플릿의 HTTP 서비스 포트이고
        8001, 8081은 Pod 기본 프로그램이 써서 쓰지 않음)
    ⑥ 실습 데이터: data/ 6개
    ⑦ 모델: 실습 모델 2개가 HF 캐시에 있는지 (받지 않고 확인만), HF 캐시 위치
    ⑧ 디스크: 아직 받지 않은 모델이 들어갈 여유
    ⑨ 학습 연산: GPU에서 bf16 행렬 곱 1번, 4비트 층 계산 1번
    ⑩ 학생 모델: GPU에 올려 티켓 1건의 답을 생성해 봄 (앞 항목에 실패가 없을 때만)
    ⑪ LLM 서버: 켜기 → 도구 호출 1건 → 끄기 (앞 항목에 실패가 없을 때만)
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
    bf16: 16비트 부동소수점(bfloat16)
    4비트 층: 가중치를 4비트로 줄여 담은 층(QLoRA 학습에 씀)
    LoRA: 원래 가중치는 그대로 두고 작은 행렬만 학습하는 방식
    venv: 파이썬 가상환경
    pyc: 공용 venv의 python 단축 명령
    포트: 서버가 요청을 받는 번호
    LLM: 대규모 언어 모델
    Pod: RunPod의 개인 GPU 서버
    컨테이너 디스크: Pod를 끄면 지워지는 디스크(/root)
    볼륨: Pod를 꺼도 남는 디스크(/workspace)
실행: pyc ex00_env_check.py
산출: 화면 출력 (마지막 줄이 [PASS] ex00 이면 통과)
"""

import importlib
import json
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

HERE = os.path.dirname(os.path.abspath(__file__))    # 이 파일이 있는 폴더(week7)
POD_SETUP = "bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh"   # 준비 스크립트 실행 명령
# 불러와 볼 패키지(앞 11개)와 도우미 모듈(뒤 6개)
PACKAGES = ["requests", "numpy", "matplotlib", "huggingface_hub", "torch", "transformers", "peft",
            "trl", "datasets", "accelerate", "bitsandbytes",
            "axlab_common", "serving_utils", "harness_common", "security_common", "ticket_common",
            "train_common"]
VRAM_MIN_MIB = 12000        # 실습에 필요한 GPU 메모리의 아래 한계(학습 중 최대치 + 여유)
GPU_BUSY_MIB = 1000         # 시작 전에 이보다 많이 쓰고 있으면 남은 서버를 의심
# 실습이 쓰는 포트
#   use: 쓰는 곳
PORTS = [
    {"port": 9540, "use": "llama-server(에이전트, 교사 모델), M12 ex01~ex03, M14 ex07"},
    {"port": 9541, "use": "llama-server(학생 모델 + 어댑터), M14 ex09"},
]
# 실습 데이터(이 폴더 기준 경로)
DATA_FILES = ["data/tasks_m11.json", "data/attacks_m12.json", "data/tickets_train.jsonl",
              "data/tickets_val.jsonl", "data/tickets_test.jsonl", "data/raft_samples.jsonl"]
# 실습 모델 목록
# tools_fetch.py의 MODELS와 같은 내용 → 고치면 두 파일 모두 고칠 것
#   repo: HF 저장소 이름
#   gb: 받는 크기(GB)
#   use: 쓰는 실습
#   files: 캐시에 있는지 확인할 파일들
MODELS = [
    {
        "repo": "unsloth/Qwen3.5-4B-GGUF",
        "gb": 2.741,
        "use": "에이전트와 교사 모델, M12 ex01~ex03, M14 ex07",
        "files": ["Qwen3.5-4B-Q4_K_M.gguf"],
    },
    {
        "repo": "Qwen/Qwen3.5-0.8B",
        "gb": 1.760,
        "use": "학생 모델, M13 ex04~ex06, M14 ex07~ex09",
        "files": ["config.json", "model.safetensors-00001-of-00001.safetensors",
                  "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
                  "chat_template.jinja"],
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

    입력: finder: 인자 없이 부르면 경로(문자열)를 돌려주는 함수 (예: serving_utils.find_llama_server)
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
    """path가 있는 디스크의 여유 공간.

    입력: path: 폴더 경로(아직 없는 폴더면 이미 있는 상위 폴더를 기준으로 봄)
    반환: 결과 dict
      folder(기준으로 본 폴더)
      free_gb(여유 GB)
    """
    current = path
    while not os.path.exists(current):      # 예: 처음 받기 전의 HF 캐시
        parent = os.path.dirname(current)
        if parent == current:               # 더 올라갈 상위 폴더가 없음
            break
        current = parent
    usage = shutil.disk_usage(current)      # 전체, 사용, 여유 바이트
    return {"folder": current, "free_gb": usage.free / 10 ** 9}


def on_pod():
    """RunPod(Linux, root 계정)에서 실행 중인지 확인.

    입력: 없음
    반환: True(Pod) / False(Windows 등 다른 PC)
    """
    return os.name == "posix" and os.access("/root", os.W_OK)


# ---------- 점검 ①~⑪ ----------
def setup_modules():
    """① 패키지와 도우미 모듈을 불러와 dict로 모음, 못 불러온 것은 [실패]로 알림.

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
        text = f"GPU 메모리 {total:,} MiB < {VRAM_MIN_MIB:,} MiB"
        text = text + " → 메모리 부족 오류가 나면 강사에게 알림"
        report("경고", "GPU", text)
    if used > GPU_BUSY_MIB:
        text = f"시작 전인데 GPU 메모리 {used:,} MiB 사용 중"
        if on_pod():
            text = text + " → 남은 서버 정리: pkill -f llama-server → nvidia-smi 로 확인"
            report("경고", "GPU", text)
        else:       # 개인 PC는 바탕 화면이 GPU 메모리를 씀
            text = text + ", 바탕 화면이 쓰는 양 포함 → 남은 llama-server가 없는지만 확인"
            report("안내", "GPU", text)


def check_llama_server(modules):
    """③ 실습이 켜는 llama-server 실행 파일과 버전 (입력: modules / 반환: 없음)."""
    su = modules["serving_utils"]
    if su is None:
        text = "serving_utils를 불러오지 못해 점검 생략 → '패키지' 줄부터 해결"
        report("실패", "llama-server", text)
        return
    server = path_or_empty(su.find_llama_server)   # 괄호 없이 함수 자체를 넘김 → path_or_empty가 부름
    if server == "":
        text = f"llama-server를 찾지 못함 → {POD_SETUP} 다시 실행 → source ~/.bashrc"
        report("실패", "llama-server", text)
        return
    result = run_command([server, "--version"])
    version = ""
    lines = result["output"].split("\n")
    for line in lines:      # 앞에 GPU 장치 줄이 올 수 있어 version으로 시작하는 줄을 찾음
        if line.startswith("version"):
            version = line.strip()
            break
    if not result["ok"] or version == "":
        text = f"llama-server --version 실행 실패, {server} → {POD_SETUP} 다시 실행"
        report("실패", "llama-server", text)
        return
    report("OK", "llama-server", f"{server}, {version}")


def check_convert_scripts(modules):
    """④ llama.cpp 소스의 변환 스크립트 2개가 있는지 (입력: modules / 반환: 없음)."""
    su = modules["serving_utils"]
    if su is None:
        text = "serving_utils를 불러오지 못해 점검 생략 → '패키지' 줄부터 해결"
        report("실패", "변환 스크립트", text)
        return
    source = path_or_empty(su.find_llama_source)
    if source == "":
        text = "convert_lora_to_gguf.py를 찾지 못함 → echo $LLAMA_CPP_SRC 확인"
        text = text + f", 없으면 {POD_SETUP} 다시 실행 → source ~/.bashrc"
        report("실패", "변환 스크립트", text)
        return
    names = ["convert_hf_to_gguf.py", "convert_lora_to_gguf.py"]
    missing = []
    for name in names:
        if not os.path.isfile(os.path.join(source, name)):
            missing.append(name)
    if len(missing) > 0:
        text = ", ".join(missing) + f" 없음, {source} → {POD_SETUP} 다시 실행"
        report("실패", "변환 스크립트", text)
        return
    report("OK", "변환 스크립트", source + ", " + ", ".join(names))


def check_ports(modules):
    """⑤ 실습이 쓰는 포트 2개가 비어 있는지, 사용 중이면 누가 쓰는지 (입력: modules / 반환: 없음)."""
    su = modules["serving_utils"]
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
        if su is not None:
            leftover = su.is_llama_server(port)     # /health 응답이 llama-server의 것이면 True
        text = f"{port} 사용 중, 쓰는 곳: {item['use']}"
        if leftover:
            text = text + ", 남은 llama-server → pkill -f llama-server 후 nvidia-smi 로 확인"
        else:
            text = text + ", llama-server가 아닌 프로그램 →"
            text = text + " 끝나지 않은 실습이 있으면 Ctrl+C로 끝내고, 아니면"
            text = text + f" ss -ltnp | grep :{port} 로 확인하고 강사에게 알림"
        report("실패", "포트", text)


def check_data(modules):
    """⑥ 실습 데이터 6개 (입력: modules: 쓰지 않음 / 반환: 없음)."""
    missing = []
    for name in DATA_FILES:
        parts = name.split("/")
        path = HERE
        for part in parts:      # '/'로 나눈 조각을 차례로 이어 경로를 만듦
            path = os.path.join(path, part)
        if not os.path.isfile(path):
            missing.append(name)
    if len(missing) == 0:
        report("OK", "데이터", ", ".join(DATA_FILES))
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
    for name in model["files"]:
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
    total = len(model["files"])
    if count == total:
        text = f"{detail}, HF 캐시에 없음 → pyc tools_fetch.py"
    else:               # 일부만 있음 = 받다가 끊긴 상태 → 다시 실행하면 이어서 받음
        text = f"{detail}, 확인 파일 {total}개 중 {count}개 없음 → pyc tools_fetch.py"
    report("실패", "모델", text)


def check_models(modules):
    """⑦ HF 캐시 위치와 실습 모델 2개 (받지 않고 확인만) (입력: modules / 반환: 없음)."""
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
    """⑧ 디스크 여유: 아직 받지 않은 모델이 HF 캐시 디스크에 들어가는지 (입력: modules / 반환: 없음)."""
    cache = STATE["hf_cache"]
    if cache == "":
        report("안내", "디스크", "HF 캐시 위치를 몰라 점검 생략 → df -h /root 로 직접 확인")
        return
    need = STATE["need_models_gb"]      # 아직 받지 않은 모델
    disk = disk_info(cache)
    free = disk["free_gb"]
    # {free:,.1f} = 천 단위 쉼표, 소수 첫째 자리까지
    text = f"{disk['folder']}, 여유 {free:,.1f} GB, 받을 모델 {need:.1f} GB"
    if free >= need + 1.0:              # 1GB는 남겨 둘 여유
        report("OK", "디스크", text)
    else:
        text = text + " → df -h /root 확인, 강사에게 알림(Container Disk 확장)"
        report("경고", "디스크", text)


def check_training_ops(modules):
    """⑨ GPU에서 bf16 행렬 곱 1번, 4비트 층 계산 1번을 해 봄 (입력: modules / 반환: 없음)."""
    torch = modules["torch"]
    bitsandbytes = modules["bitsandbytes"]
    if torch is None or bitsandbytes is None:
        text = "torch 또는 bitsandbytes를 불러오지 못해 점검 생략 → '패키지' 줄부터 해결"
        report("실패", "학습 연산", text)
        return
    if not torch.cuda.is_available():
        text = f"torch {torch.__version__}가 GPU를 찾지 못함 → nvidia-smi 확인"
        text = text + f", {POD_SETUP} 다시 실행"
        report("실패", "학습 연산", text)
        return
    values = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)   # 64×64 무작위 행렬
    product = values @ values                                          # @ = 행렬 곱
    product_ok = bool(torch.isfinite(product).all())                   # 모든 값이 유한한 수인가
    # 4비트 층 하나(입력 64, 출력 64)를 GPU에 올려 2건을 계산해 봄
    layer = bitsandbytes.nn.Linear4bit(64, 64, compute_dtype=torch.bfloat16, quant_type="nf4")
    layer = layer.cuda()
    output = layer(torch.randn(2, 64, device="cuda", dtype=torch.bfloat16))
    layer_ok = bool(torch.isfinite(output).all())
    capability = torch.cuda.get_device_capability(0)    # GPU 세대 번호(예: 8, 6)
    detail = f"torch {torch.__version__}, CUDA {torch.version.cuda}"
    detail = detail + f", GPU 세대 sm_{capability[0]}{capability[1]}"
    if product_ok and layer_ok:
        report("OK", "학습 연산", detail + ", bf16 행렬 곱, 4비트 층 계산")
    else:
        text = detail + f", bf16 행렬 곱 {product_ok}, 4비트 층 {layer_ok}"
        report("실패", "학습 연산", text + " → 강사에게 이 줄을 보여 줄 것")


def check_student_model(modules):
    """⑩ 학생 모델을 GPU에 올려 티켓 1건의 답을 생성해 봄 (입력: modules / 반환: 없음)."""
    if len(STATE["fail"]) > 0:      # 앞에서 실패가 있으면 모델을 올리지 않음
        text = "앞 항목에 [실패]가 있어 점검 생략 → 실패를 해결한 뒤 다시 실행"
        report("안내", "학생 모델", text)
        return
    train = modules["train_common"]
    tickets = modules["ticket_common"]
    row = tickets.load_split("test")[0]
    tokenizer = train.load_tokenizer()
    train.reset_gpu_peak()
    model = train.load_model()
    prompt = train.chat_prompt(tokenizer, tickets.to_messages(row))
    answers = train.generate(model, tokenizer, [prompt])
    peak = train.gpu_peak_gib()
    model = None
    train.free_gpu()
    predicted = tickets.parse_pred(answers[0])
    detail = f"{train.BASE_MODEL}, 답 {answers[0].strip()[:60]}, GPU 메모리 최대 {peak} GiB"
    if predicted is not None:
        report("OK", "학생 모델", detail)
    else:
        text = detail + " → 답이 JSON 꼴이 아님, 강사에게 이 줄을 보여 줄 것"
        report("실패", "학생 모델", text)


def check_llm_server(modules):
    """⑪ LLM 서버를 켜서 도구 호출 1건을 해 보고 끔 (입력: modules / 반환: 없음)."""
    if len(STATE["fail"]) > 0:      # 앞에서 실패가 있으면 서버를 켜지 않음
        report("안내", "LLM 서버", "앞 항목에 [실패]가 있어 점검 생략 → 실패를 해결한 뒤 다시 실행")
        return
    su = modules["serving_utils"]
    harness = modules["harness_common"]
    server = su.start_llm_server("ex00_llm.log")
    messages = [{"role": "user", "content": "calculate 도구로 24 - 19.8 을 계산해 줘."}]
    called = su.chat_tools(server["base_url"], messages, harness.specs(["calculate"]), 128)
    su.stop_server(server)
    startup = server["startup_sec"]
    names = []
    for call in called["tool_calls"]:
        names.append(call["name"])
    # {startup:.1f} = 소수 첫째 자리까지 표시
    detail = f"기동 {startup:.1f}초, 모델 {server['model']}, 도구 호출 " + ", ".join(names)
    if "calculate" in names:
        report("OK", "LLM 서버", detail)
    else:
        text = detail + " → 도구 호출(calculate)이 예상과 다름"
        text = text + ", results/logs/ex00_llm.log 를 강사에게 보여 줄 것"
        report("실패", "LLM 서버", text)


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
    print("== 수업 7 환경 점검 (M12 에이전트 하네스 III, M13 파인튜닝, M14 증류와 선호학습)",
          flush=True)
    run_check("파이썬", check_python, None)     # 패키지를 불러오기 전에 파이썬부터 확인
    modules = setup_modules()
    run_env_check(modules)
    passed = log_summary()
    debug_exit_code(passed)


def run_env_check(modules):
    """항목별 점검을 차례로 실행 (입력: modules: 불러온 모듈 dict / 반환: 없음)."""
    run_check("GPU", check_gpu, modules)
    run_check("llama-server", check_llama_server, modules)
    run_check("변환 스크립트", check_convert_scripts, modules)
    run_check("포트", check_ports, modules)
    run_check("데이터", check_data, modules)
    run_check("모델", check_models, modules)
    run_check("디스크", check_disk, modules)
    run_check("학습 연산", check_training_ops, modules)
    run_check("학생 모델", check_student_model, modules)
    run_check("LLM 서버", check_llm_server, modules)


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
