"""수업 7 실습 LLM 서버 도우미: llama-server 찾기, 켜기, 끄기, 채팅 요청, 도구를 쓰는 채팅 요청, 어댑터 서빙

- 실습 파일은 이 모듈을 통째로 불러 씀: import serving_utils → serving_utils.함수이름(...)
- 서버 두 가지를 llama-server(GGUF)로 켜고 OpenAI 호환 HTTP로 부름
  - LLM 서버: 에이전트(M12)와 교사 모델(M14)
      기본 모델: unsloth/Qwen3.5-4B-GGUF 의 Qwen3.5-4B-Q4_K_M.gguf
      기본 포트: 9540
  - 어댑터 서버: 학생 모델 하나에 LoRA 어댑터 여러 개를 올리고 요청마다 고름(M14)
      기본 모델: Qwen/Qwen3.5-0.8B 를 GGUF로 바꾼 파일
      기본 포트: 9541
  - 생각(thinking) 출력은 끔
- 환경 변수(선택)
    AX_LLM_REPO      LLM 서버 모델의 HF 저장소 이름
    AX_LLM_FILE      그 안의 GGUF 파일 이름
    AX_LLM_MMPROJ    이미지 입력용 GGUF 파일 이름(기본 none: 이미지 입력 없이 켬)
    AX_LLM_PORT      LLM 서버 포트(기본 9540)
    AX_LLM_CTX       요청 하나가 쓸 수 있는 컨텍스트 길이(기본 8192 토큰)
    AX_LLM_PARALLEL  동시에 처리할 요청 수(기본 1, start_llm_server에 수를 직접 넘기면 그 값을 씀)
    AX_LLM_BASE_URL  이미 켜 둔 서버 주소(있으면 새로 켜지 않고 그 서버를 씀)
    AX_BASE_MODEL    학생 모델의 HF 저장소 이름(기본 Qwen/Qwen3.5-0.8B)
    AX_LORA_PORT     어댑터 서버 포트(기본 9541)
- 실행 파일 위치
  - 환경 변수 LLAMA_SERVER(파일 경로) > LLAMA_CPP_DIR(폴더)
    > /workspace/llama.cpp/build/bin > /root/llama.cpp/build/bin
    > (Windows) 상위 폴더의 _shared/bin/llama-* > PATH
- 변환 스크립트(convert_hf_to_gguf.py, convert_lora_to_gguf.py) 위치
  - 환경 변수 LLAMA_CPP_SRC > /workspace/llama.cpp > /root/llama.cpp
    > (Windows) 상위 폴더의 _shared/bin/llama.cpp-*
- 모델 캐시: 환경 변수 HF_HOME(RunPod: /root/hf) — 코드에 적어 두지 않음
- 약속
  - 경로는 모두 문자열
  - 값을 여러 개 돌려줄 때는 dict 하나
  - 서버는 start_ / stop_server 한 쌍
  - 실습이 중간에 멈춰도 이 모듈이 켠 서버는 프로그램이 끝날 때 자동으로 끔(atexit)
- 메시지 꼴(chat_tools에 넘기는 리스트의 원소)
    {"role": "system", "content": 글}
    {"role": "user", "content": 글}
    {"role": "assistant", "content": 글, "tool_calls": [{"name": 도구 이름, "arguments": 인자 dict}]}
    {"role": "tool", "name": 도구 이름, "content": 도구 결과 글}

기호
  GGUF: llama.cpp 모델 파일 형식
  LoRA: 원래 가중치는 그대로 두고 작은 행렬 두 개만 학습하는 방식
  어댑터: LoRA로 학습한 작은 가중치 묶음(원래 모델에 덧붙여 씀)
  scale: 어댑터를 얼마나 세게 더할지(1.0 = 그대로, 0.0 = 쓰지 않음)
  mmproj: 이미지를 모델이 읽는 벡터로 바꾸는 부분을 담은 파일(multimodal projector)
  HF: Hugging Face
  PATH: 실행 파일을 찾는 폴더 목록
  /health: 서버 준비 상태 확인 주소(준비되면 200)
  슬롯: llama-server가 요청 하나를 처리하는 자리(-np 로 개수를 정함)
  ctx: 컨텍스트 길이(토큰)
  tools: 모델에 알려 주는 도구 목록(이름, 설명, 인자 스키마)
  tool_calls: 모델이 부르겠다고 답한 도구 호출 목록
  seed: 난수의 출발값(같은 seed면 같은 순서로 뽑음)
  temperature: 0이면 늘 가장 확률 높은 토큰, 클수록 고르게 뽑음
  top_p: 확률이 높은 토큰부터 합이 이 값이 될 때까지만 후보로 남김
  bf16: 16비트 부동소수점(bfloat16)
자가 점검: pyc serving_utils.py   (서버 켜기 → 채팅 1건 → 도구 호출 1건 → 끄기)
"""

import atexit
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import requests

import axlab_common as ax   # HF 캐시 위치를 먼저 정함 → huggingface_hub보다 앞에서 불러옴

from huggingface_hub import hf_hub_download, snapshot_download

HERE = ax.HERE                                       # 이 파일이 있는 폴더(week7)
RESULTS = ax.RESULTS                                 # 결과 폴더
LOGS = ax.LOGS                                       # 로그 폴더(서버 기동 로그)
LLAMA_DIRS = ["/workspace/llama.cpp/build/bin", "/root/llama.cpp/build/bin"]   # 볼륨 빌드, 컨테이너 디스크 빌드
LLM_REPO = ax.env_or_default("AX_LLM_REPO", "unsloth/Qwen3.5-4B-GGUF")     # 생성 LLM의 HF 저장소
LLM_FILE = ax.env_or_default("AX_LLM_FILE", "Qwen3.5-4B-Q4_K_M.gguf")      # 그 안의 GGUF 파일
LLM_MMPROJ = ax.env_or_default("AX_LLM_MMPROJ", "none")                    # 이미지 입력용 파일(쓰지 않음)
LLM_PORT = int(ax.env_or_default("AX_LLM_PORT", "9540"))                   # LLM 서버 포트
LLM_CTX = int(ax.env_or_default("AX_LLM_CTX", "8192"))                     # 요청 하나의 컨텍스트 길이
LLM_PARALLEL = int(ax.env_or_default("AX_LLM_PARALLEL", "1"))              # 슬롯 수(동시 요청 수)
STUDENT_REPO = ax.env_or_default("AX_BASE_MODEL", "Qwen/Qwen3.5-0.8B")     # 학생 모델의 HF 저장소
LORA_PORT = int(ax.env_or_default("AX_LORA_PORT", "9541"))                 # 어댑터 서버 포트
LORA_CTX = 2048                                      # 어댑터 서버에서 요청 하나의 컨텍스트 길이
LORA_PARALLEL = 4                                    # 어댑터 서버의 슬롯 수
SOURCE_DIRS = ["/workspace/llama.cpp", "/root/llama.cpp"]   # llama.cpp 소스(변환 스크립트) 폴더 후보
NO_THINK = {"enable_thinking": False}                # 채팅 템플릿에 넘기는 값: 생각 출력 끔
TOP_P = 0.9                                          # 뽑을 후보로 남기는 확률 합(temperature 0이면 영향 없음)
RUNNING_SERVERS = []                                 # 이 모듈이 켠 서버 목록 → 프로그램이 끝날 때 끔
STATE = {"exit_handlers": False}                     # 종료 신호 처리를 이미 걸었는지


# ---------- 주소, 모델 파일 ----------
def server_root(base_url):
    """서버 주소 끝의 "/" 와 "/v1"을 떼어 냄.

    입력: base_url: 서버 주소(예: "http://127.0.0.1:9540/v1")
    반환: 주소(문자열, 예: "http://127.0.0.1:9540")
    """
    url = base_url.strip()
    while url.endswith("/"):
        url = url[:-1]   # 슬라이스 [:-1] = 마지막 글자 하나를 뺀 나머지
    if url.endswith("/v1"):
        url = url[:-3]
    return url


def find_gguf(repo, filename):
    """HF 캐시에서 GGUF 파일 경로를 찾음, 캐시에 없으면 내려받음.

    입력
      repo: HF 저장소 이름(예: "unsloth/Qwen3.5-4B-GGUF")
      filename: GGUF 파일 이름
    반환: 파일 경로(문자열)
    """
    try:
        return hf_hub_download(repo, filename, local_files_only=True)   # 캐시만 봄(네트워크 없이)
    except Exception:   # 캐시에 없음 → 내려받음(처음 한 번)
        print(f"[안내] 캐시에 없어 내려받음: {repo}, {filename}", flush=True)
        return hf_hub_download(repo, filename)


# ---------- llama-server 찾기 ----------
def windows_llama_dirs(prefix="llama-"):
    """Windows PC에서 llama.cpp 폴더 후보를 찾음(상위 폴더의 _shared/bin 안에서 이름 앞부분으로 고름).

    입력: prefix: 폴더 이름의 앞부분("llama-" = 실행 파일 폴더, "llama.cpp" = 소스 폴더)
    반환: 폴더 경로 리스트(Windows가 아니거나 없으면 빈 리스트)
    """
    found = []
    if os.name != "nt":   # nt = Windows
        return found
    folder = HERE
    for step in range(5):   # 이 폴더에서 위로 다섯 단계까지 올라가며 _shared/bin을 찾음
        bin_dir = os.path.join(folder, "_shared", "bin")
        if os.path.isdir(bin_dir):
            names = sorted(os.listdir(bin_dir))
            for name in names:
                if name.startswith(prefix):
                    found.append(os.path.join(bin_dir, name))
        folder = os.path.dirname(folder)
    return found


def find_llama_server():
    """llama-server 실행 파일을 찾음.

    입력: 없음
    반환
      실행 파일 경로(문자열)
      못 찾으면 FileNotFoundError
    - 찾는 순서: 환경 변수 LLAMA_SERVER(파일 경로) → LLAMA_CPP_DIR(폴더)
      → /workspace/llama.cpp/build/bin → /root/llama.cpp/build/bin
      → (Windows) 상위 폴더의 _shared/bin/llama-* → PATH
    """
    direct = ax.env_or_default("LLAMA_SERVER", "")
    if direct != "":
        if os.path.isfile(direct):
            return direct
    file_names = ["llama-server"]
    if os.name == "nt":   # Windows는 실행 파일 이름에 .exe가 붙음
        file_names = ["llama-server.exe", "llama-server"]
    folders = [ax.env_or_default("LLAMA_CPP_DIR", "")]
    for folder in LLAMA_DIRS:   # 볼륨 빌드 → 컨테이너 디스크 빌드 순
        folders.append(folder)
    for folder in windows_llama_dirs():
        folders.append(folder)
    for folder in folders:
        for file_name in file_names:
            if folder != "":
                candidate = os.path.join(folder, file_name)
                if os.path.isfile(candidate):
                    return candidate
    found = shutil.which("llama-server")
    if found:
        return found
    raise FileNotFoundError(
        "llama-server를 찾지 못함 → echo $LLAMA_CPP_DIR 확인, "
        "없으면 bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh 다시 실행")


# ---------- 서버 공통 ----------
def is_ready(base_url):
    """서버의 /health가 200(준비 완료)인지 확인.

    입력: base_url: 서버 주소(예: "http://127.0.0.1:9540")
    반환: True(준비됨) / False(응답 없음, 아직 모델을 올리는 중)
    """
    try:
        response = requests.get(server_root(base_url) + "/health", timeout=2)
    except requests.RequestException:   # 접속 실패 = 아직 안 뜸
        return False
    return response.status_code == 200


def is_llama_server(port):
    """그 포트에서 llama-server가 응답하는지 확인(끄지 않고 남은 서버를 찾을 때).

    입력: port: 포트 번호
    반환: True(/health 응답이 {"status": "ok"}) / False(응답 없음, 다른 서버)
    """
    try:
        response = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
        body = response.json()
    except (requests.RequestException, ValueError):
        return False
    if response.status_code != 200:
        return False
    if not isinstance(body, dict):
        return False
    return body.get("status") == "ok"


def wait_ready(base_url, timeout=180):
    """서버의 /health가 200이 될 때까지 기다림.

    입력
      base_url: 서버 주소
      timeout: 기다릴 최대 시간(초)
    반환
      준비까지 걸린 시간(초)
      시간 안에 준비되지 않으면 TimeoutError
    """
    start = time.time()
    while time.time() - start < timeout:
        if is_ready(base_url):
            return time.time() - start
        time.sleep(0.5)
    raise TimeoutError(f"{base_url} 준비 시간 초과({timeout}초)")


def log_tail(path, count=15):
    """로그 파일의 마지막 몇 줄을 읽음(실패 원인을 화면에 보여 줄 때 씀).

    입력
      path: 로그 파일 경로
      count: 줄 수
    반환
      마지막 count줄(문자열)
      파일을 못 읽으면 ""
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().split("\n")
    except OSError:
        return ""
    return "\n".join(lines[-count:])   # 슬라이스 [-count:] = 끝에서 count줄


def launch_server(name, command, port, log_name, timeout, stop_timeout):
    """서버 명령을 백그라운드로 실행하고 /health가 준비될 때까지 기다림(start_… 함수가 부름).

    입력
      name: 서버 이름(오류 문구용)
      command: 실행할 명령 리스트
      port: 포트 번호
      log_name: results/logs에 남길 로그 파일 이름
      timeout: 준비를 기다릴 최대 시간(초)
      stop_timeout: 끌 때 스스로 끝나기를 기다릴 시간(초)
    반환: 서버 정보 dict
      name
      base_url(예: http://127.0.0.1:9540)
      port
      startup_sec(준비까지 걸린 초)
      log_path(로그 파일 경로)
      command(실행한 명령 리스트)
      reused(False = 이 모듈이 켠 서버)
      process(서버 프로세스)
      log_file(열어 둔 로그 파일)
      stop_timeout
    """
    path = ax.log_path(log_name)
    log_file = open(path, "w", encoding="utf-8", errors="replace")
    log_file.write("CMD: " + " ".join(command) + "\n")   # 로그 첫 줄에 실행한 명령을 남김
    log_file.flush()
    # start_new_session: 새 세션으로 띄워 터미널 Ctrl+C가 서버에 바로 가지 않게 함(끄기는 stop_server가 함)
    process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT,
                               start_new_session=True)
    server = {
        "name": name,
        "base_url": f"http://127.0.0.1:{port}",
        "port": port,
        "startup_sec": None,
        "log_path": path,
        "command": command,
        "reused": False,
        "process": process,
        "log_file": log_file,
        "stop_timeout": stop_timeout,
    }
    RUNNING_SERVERS.append(server)   # 끝날 때 자동으로 끌 목록에 올림
    install_exit_handlers()
    start = time.time()
    while not is_ready(server["base_url"]):
        if process.poll() is not None:   # 준비되기 전에 서버가 죽음(모델 경로, GPU 메모리 부족 등)
            code = process.returncode
            stop_server(server)
            message = f"{name} 기동 실패(종료 코드 {code}), 로그: {path}"
            tail = log_tail(path)
            if tail != "":
                message = message + "\n--- 로그 마지막 줄 ---\n" + tail
            raise RuntimeError(message)
        if time.time() - start > timeout:
            stop_server(server)
            raise TimeoutError(f"{name}(:{port})가 {timeout}초 안에 준비되지 않음, 로그: {path}")
        time.sleep(0.5)
    server["startup_sec"] = time.time() - start
    return server


def stop_server(server):
    """start_llm_server, start_llama_server가 돌려준 서버를 끔.

    입력: server: 서버 정보 dict
    반환: 없음
    - 이미 꺼져 있으면 아무 일도 하지 않음
    - reused가 True(다른 곳에서 켠 서버)면 끄지 않음
    """
    if server["reused"]:
        return
    process = server["process"]
    if process.poll() is None:   # 아직 실행 중 → 끝내라는 신호를 보내고 기다림
        process.terminate()
        try:
            process.wait(timeout=server["stop_timeout"])
        except subprocess.TimeoutExpired:   # 시간 안에 안 끝나면 강제 종료
            process.kill()
            process.wait()
    if hasattr(os, "killpg"):   # Linux: 서버가 만든 자식 프로세스가 남아 있으면 함께 정리
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:   # 남은 프로세스 없음
            pass
    log_file = server["log_file"]
    if not log_file.closed:
        log_file.close()
    remaining = []
    for other in RUNNING_SERVERS:   # 자동으로 끌 목록에서 이 서버를 뺌
        if other is not server:
            remaining.append(other)
    RUNNING_SERVERS.clear()
    for other in remaining:
        RUNNING_SERVERS.append(other)


def stop_all_servers():
    """아직 켜져 있는 서버를 모두 끔(프로그램이 끝날 때 자동 실행).

    입력: 없음
    반환: 없음
    """
    while len(RUNNING_SERVERS) > 0:
        stop_server(RUNNING_SERVERS[0])


def exit_on_signal(signal_number, frame):
    """종료 신호(터미널 닫힘, kill)를 받으면 정상 종료로 바꿈 → 끝나면서 서버도 꺼짐.

    입력
      signal_number: 받은 신호 번호
      frame: 신호를 받은 순간의 실행 위치(쓰지 않음)
    반환: 없음(프로그램을 끝냄)
    """
    sys.exit(128 + signal_number)


def install_exit_handlers():
    """종료 신호를 받아도 서버가 남지 않게 신호 처리를 걺(서버를 처음 켤 때 한 번).

    입력: 없음
    반환: 없음
    """
    if STATE["exit_handlers"]:
        return
    STATE["exit_handlers"] = True
    for name in ["SIGTERM", "SIGHUP", "SIGBREAK"]:   # kill, 터미널 닫힘, (Windows) Ctrl+Break
        if hasattr(signal, name):   # 그 신호가 없는 운영체제에서는 건너뜀
            try:
                signal.signal(getattr(signal, name), exit_on_signal)
            except ValueError:   # 메인 스레드가 아니면 걸 수 없음 → 그대로 둠
                pass


# ---------- llama-server 켜기 ----------
def start_llama_server(model_path, port, extra_args, log_name):
    """llama-server를 켜고 준비될 때까지 기다림.

    입력
      model_path: GGUF 파일 경로
      port: 포트 번호
      extra_args: 추가 옵션 리스트(없으면 [])
      log_name: results/logs에 남길 로그 파일 이름
    반환: 서버 정보 dict(launch_server와 같음) — 요청은 server["base_url"]로 보냄
    - 실행 명령: llama-server -m 모델 --port 포트 --host 127.0.0.1 -ngl 99 + extra_args
    - 포트를 이미 다른 프로그램이 쓰고 있으면 켜지 않고 오류로 알림(남은 서버부터 정리)
    - 다 쓰면 stop_server(반환값)로 끔
    - 중간에 멈춰도 프로그램이 끝날 때 자동으로 끔
    """
    if ax.port_in_use(port):
        owner = "llama-server가 아닌 프로그램"
        if is_llama_server(port):
            owner = "끄지 않고 남은 llama-server"
        raise RuntimeError(
            f"포트 {port}를 이미 쓰는 중({owner}) → 남은 서버 정리: pkill -f llama-server "
            f"(확인: ss -ltnp | grep :{port})")
    command = [find_llama_server(), "-m", model_path, "--port", str(port),
               "--host", "127.0.0.1", "-ngl", "99"]   # -ngl 99: 모든 층을 GPU에 올림
    for option in extra_args:
        command.append(str(option))
    return launch_server("llama-server", command, port, log_name, 180, 20)


def start_llm_server(log_name="llm-server.log", parallel=None):
    """실습용 LLM 서버(llama-server)를 켜고 준비될 때까지 기다림.

    입력
      log_name: results/logs에 남길 로그 파일 이름
      parallel: 슬롯 수(동시에 처리할 요청 수, None이면 LLM_PARALLEL)
                요청을 하나씩 보내는 실습은 1, chat_many로 여러 건을 함께 보내는 실습은 4
    반환: 서버 정보 dict(launch_server의 키에 아래 키를 더함)
      model: 올린 모델 이름(GGUF 파일 이름)
      mmproj: 이미지 입력용 파일 이름(없이 켰으면 "")
      parallel: 슬롯 수(동시에 처리하는 요청 수)
      ctx: 요청 하나의 컨텍스트 길이(토큰)
    - 모델, 포트, 컨텍스트 길이는 이 파일 맨 위의 LLM_… 값(환경 변수로 바꿀 수 있음)
    - 서버 옵션
        --mmproj: 이미지 입력용 파일(이미지가 든 요청을 받을 수 있게 함)
        -c: 전체 컨텍스트 길이 = 요청 하나의 길이 × 슬롯 수
        -np: 슬롯 수
        --reasoning off: 생각(thinking) 출력 끔
        --no-webui: 웹 화면 끔
    - 환경 변수 AX_LLM_BASE_URL이 있으면 새로 켜지 않고 그 서버를 씀(reused = True)
    - 다 쓰면 stop_server(반환값)로 끔, 중간에 멈춰도 프로그램이 끝날 때 자동으로 끔
    """
    if parallel is None:
        parallel = LLM_PARALLEL
    mmproj = LLM_MMPROJ
    if mmproj.lower() == "none":   # 이미지 입력 없이 켬
        mmproj = ""
    reuse_url = ax.env_or_default("AX_LLM_BASE_URL", "")
    if reuse_url != "":   # 이미 켜 둔 서버를 그대로 씀
        base_url = server_root(reuse_url)
        waited = wait_ready(base_url, 180)
        print(f"[안내] 이미 켜 둔 LLM 서버를 씀: {base_url}", flush=True)
        return {"name": "llama-server", "base_url": base_url, "port": None,
                "startup_sec": waited, "log_path": "", "command": [], "reused": True,
                "model": LLM_FILE, "mmproj": mmproj, "parallel": parallel,
                "ctx": LLM_CTX}
    model_path = find_gguf(LLM_REPO, LLM_FILE)
    total_ctx = LLM_CTX * parallel   # 슬롯마다 LLM_CTX 토큰씩 나눠 씀
    extra_args = ["-c", str(total_ctx), "-np", str(parallel),
                  "--reasoning", "off", "--no-webui"]
    if mmproj != "":   # 이미지 입력용 파일을 함께 올림
        extra_args.append("--mmproj")
        extra_args.append(find_gguf(LLM_REPO, mmproj))
    server = start_llama_server(model_path, LLM_PORT, extra_args, log_name)
    server["model"] = LLM_FILE
    server["mmproj"] = mmproj
    server["parallel"] = parallel
    server["ctx"] = LLM_CTX
    return server


def default_base_url():
    """이미 켜져 있는 LLM 서버의 주소(서버를 켜지 않는 프로그램이 요청을 보낼 때 씀).

    입력: 없음
    반환: 주소(문자열) — 환경 변수 AX_LLM_BASE_URL, 없으면 http://127.0.0.1:포트(LLM_PORT)
    예: 도구 결과를 따로 읽는 함수처럼 서버 dict를 넘겨받지 않는 곳에서 요청을 보낼 때
    """
    reuse_url = ax.env_or_default("AX_LLM_BASE_URL", "")
    if reuse_url != "":
        return server_root(reuse_url)
    return f"http://127.0.0.1:{LLM_PORT}"


# ---------- 채팅 요청 ----------
def post_chat(base_url, body):
    """채팅 요청 본문을 서버에 보내고 응답을 받음(chat, chat_tools가 부름).

    입력
      base_url: 서버 주소
      body: 요청 본문 dict(messages, max_tokens 등)
    반환: 결과 dict
      status: HTTP 상태 코드(200이면 성공)
      data: 응답 본문(dict, JSON이 아니면 {})
      seconds: 걸린 시간(초)
      detail: 응답 본문 글의 앞부분(오류 문구에 씀)
    """
    url = server_root(base_url) + "/v1/chat/completions"
    start = time.time()
    response = requests.post(url, json=body, timeout=600)
    seconds = time.time() - start
    try:
        data = response.json()
    except ValueError:   # JSON이 아닌 응답
        data = {}
    if not isinstance(data, dict):
        data = {}
    return {"status": response.status_code, "data": data, "seconds": seconds,
            "detail": response.text[:300]}


def chat(base_url, messages, max_tokens=256, temperature=0.0, seed=None, lora=None):
    """채팅 요청 1건을 보내고 답 전체를 한 번에 받음(도구 없이).

    입력
      base_url: 서버 주소(예: server["base_url"])
      messages: 메시지 리스트(예: [{"role": "user", "content": "안녕"}])
      max_tokens: 답의 최대 토큰 수
      temperature: 0이면 늘 가장 확률 높은 토큰을 고름(같은 질문에 같은 답)
      seed: 난수의 출발값(정수, None이면 서버가 정함)
            temperature가 0보다 클 때 같은 결과를 다시 얻으려고 씀
      lora: 이 요청에 쓸 어댑터 scale 리스트(lora_scales가 만들어 줌, None이면 서버 기본값)
            어댑터 서버(start_lora_server)에 보낼 때만 씀
    반환: 결과 dict
      text: 답 문자열(앞뒤 공백 제거)
      prompt_tokens: 프롬프트 토큰 수(글 + 이미지)
      completion_tokens: 생성한 토큰 수
      seconds: 걸린 시간(초)
      finish_reason: 끝난 이유("stop" = 스스로 끝냄, "length" = max_tokens에 닿음)
    - 서버가 200이 아닌 응답을 주면 RuntimeError(응답 본문 앞부분 포함)
    """
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": TOP_P,
        "chat_template_kwargs": NO_THINK,   # 생각 출력 끔
    }
    if seed is not None:
        body["seed"] = seed
    if lora is not None:
        body["lora"] = lora                 # 이 요청에만 적용할 어댑터 scale
    result = post_chat(base_url, body)
    if result["status"] != 200:
        raise RuntimeError(f"LLM 서버 오류 응답 {result['status']}: {result['detail']}")
    data = result["data"]
    choice = data["choices"][0]
    message = choice["message"]
    text = message.get("content")
    if text is None:   # 답 글자가 없는 응답
        text = ""
    usage = data.get("usage", {})
    return {
        "text": text.strip(),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "seconds": result["seconds"],
        "finish_reason": choice.get("finish_reason", ""),
    }


# ---------- 여러 요청을 동시에 ----------
def chat_worker(base_url, jobs, results, max_tokens, temperature, lora):
    """스레드 하나가 할 일: 남은 요청을 하나씩 꺼내 보내고 답을 제자리에 적음(chat_many가 부름).

    입력
      base_url: 서버 주소
      jobs: 남은 일 리스트, 원소 = {"index": 순번, "messages": 메시지 리스트, "seed": seed}
      results: 답을 적을 리스트(순번 자리에 chat의 결과 dict를 넣음)
      max_tokens, temperature, lora: chat과 같음
    반환: 없음
    - 요청이 실패하면 그 자리에 text가 ""이고 error에 오류 글이 든 dict를 적고 다음 요청으로 넘어감
    """
    while True:
        try:
            job = jobs.pop()   # 리스트 맨 뒤에서 하나 꺼냄(여러 스레드가 함께 꺼내도 겹치지 않음)
        except IndexError:     # 남은 일이 없음
            return
        try:
            reply = chat(base_url, job["messages"], max_tokens, temperature, job["seed"], lora)
            reply["error"] = ""
        except Exception as error:
            reply = {"text": "", "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0,
                     "finish_reason": "error", "error": str(error)[:200]}
        results[job["index"]] = reply


def chat_many(base_url, message_lists, max_tokens=256, temperature=0.0, seeds=None, workers=4,
              lora=None):
    """채팅 요청 여러 건을 동시에 보내고 답을 보낸 순서대로 받음.

    입력
      base_url: 서버 주소(예: server["base_url"])
      message_lists: 메시지 리스트의 리스트(요청 하나에 메시지 리스트 하나)
      max_tokens: 답의 최대 토큰 수
      temperature: 0이면 같은 질문에 같은 답
      seeds: 요청마다 쓸 seed 리스트(None이면 서버가 정함)
      workers: 동시에 보낼 요청 수(서버의 슬롯 수 이하로)
      lora: 모든 요청에 쓸 어댑터 scale 리스트(None이면 서버 기본값)
    반환: chat의 결과 dict 리스트(message_lists와 같은 순서, 키 error가 더 붙음: "" = 정상)
    예: replies = serving_utils.chat_many(server["base_url"], message_lists, 64, 0.7, seeds)
    """
    jobs = []
    for index in range(len(message_lists)):
        seed = None
        if seeds is not None:
            seed = seeds[index]
        jobs.append({"index": index, "messages": message_lists[index], "seed": seed})
    jobs.reverse()                         # 맨 뒤에서 꺼내므로 뒤집어 두면 앞 요청부터 나감
    results = [None] * len(message_lists)
    threads = []
    for number in range(workers):
        # Thread(target=함수, args=인자들): 그 함수를 따로 도는 스레드로 실행
        thread = threading.Thread(target=chat_worker,
                                  args=(base_url, jobs, results, max_tokens, temperature, lora))
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()                      # 모든 스레드가 끝날 때까지 기다림
    return results


# ---------- 어댑터 서빙: GGUF로 바꾸기, 서버 켜기 ----------
def find_llama_source():
    """llama.cpp 소스 폴더(변환 스크립트가 있는 곳)를 찾음.

    입력: 없음
    반환
      폴더 경로(문자열)
      못 찾으면 FileNotFoundError
    - 찾는 순서: 환경 변수 LLAMA_CPP_SRC → /workspace/llama.cpp → /root/llama.cpp
      → (Windows) 상위 폴더의 _shared/bin/llama.cpp-*
    """
    folders = [ax.env_or_default("LLAMA_CPP_SRC", "")]
    for folder in SOURCE_DIRS:
        folders.append(folder)
    for folder in windows_llama_dirs("llama.cpp"):   # 이름이 llama.cpp 로 시작하는 폴더(소스)
        folders.append(folder)
    for folder in folders:
        if folder != "":
            if os.path.isfile(os.path.join(folder, "convert_lora_to_gguf.py")):
                return folder
    raise FileNotFoundError(
        "llama.cpp 소스(convert_lora_to_gguf.py)를 찾지 못함 → echo $LLAMA_CPP_SRC 확인, "
        "없으면 bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh 다시 실행")


def model_folder(repo):
    """HF 캐시에서 모델 폴더(config.json, 가중치, 토크나이저가 든 곳)를 찾음, 없으면 내려받음.

    입력: repo: HF 저장소 이름(예: "Qwen/Qwen3.5-0.8B") 또는 이미 있는 폴더 경로
    반환: 폴더 경로(문자열)
    """
    if os.path.isdir(repo):   # 폴더 경로를 넘겼으면 그대로(합친 모델 폴더 등)
        return repo
    try:
        return snapshot_download(repo, local_files_only=True)   # 캐시만 봄(네트워크 없이)
    except Exception:   # 캐시에 없음 → 내려받음(처음 한 번)
        print(f"[안내] 캐시에 없어 내려받음: {repo}", flush=True)
        return snapshot_download(repo)


def newest_change(folder):
    """폴더 바로 아래 파일들 가운데 가장 늦게 고쳐진 시각을 찾음(run_convert가 부름).

    입력: folder: 폴더 경로
    반환: 시각(초 단위 숫자, 클수록 나중), 파일이 없으면 0.0
    """
    newest = 0.0
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            changed = os.path.getmtime(path)   # 그 파일이 마지막으로 고쳐진 시각
            if changed > newest:
                newest = changed
    return newest


def run_convert(script_name, arguments, out_path, log_name):
    """llama.cpp 변환 스크립트를 실행해 GGUF 파일을 만듦(convert_… 함수가 부름).

    입력
      script_name: 스크립트 파일 이름(예: "convert_lora_to_gguf.py")
      arguments: 스크립트에 넘길 인자 리스트(첫 원소 = 바꿀 모델 또는 어댑터의 폴더)
      out_path: 만들 GGUF 파일 경로
      log_name: results/logs에 남길 로그 파일 이름
    반환: 결과 dict
      path: GGUF 파일 경로
      seconds: 걸린 시간(초, 이미 있어서 건너뛰었으면 0.0)
      size_mb: 파일 크기(MB = 10^6바이트)
      skipped: 이미 있는 파일이라 다시 만들지 않았으면 True
    - GGUF 파일이 이미 있고 원본 폴더보다 나중에 만든 것이면 다시 만들지 않음
    - 원본 폴더가 더 나중에 고쳐졌으면(어댑터를 다시 학습함) 다시 만듦
    """
    if os.path.isfile(out_path):
        if os.path.getmtime(out_path) >= newest_change(arguments[0]):
            size_mb = round(os.path.getsize(out_path) / 10 ** 6, 1)
            return {"path": out_path, "seconds": 0.0, "size_mb": size_mb, "skipped": True}
        os.remove(out_path)              # 원본이 더 새것 → 옛 GGUF를 지우고 다시 만듦
    script = os.path.join(find_llama_source(), script_name)
    command = [sys.executable, script]   # sys.executable = 지금 실행 중인 파이썬(같은 venv)
    for argument in arguments:
        command.append(argument)
    command.append("--outfile")
    command.append(out_path)
    env = dict(os.environ)               # 지금 환경 변수를 복사해 한 가지만 더함
    env["PYTHONUTF8"] = "1"              # 변환 스크립트의 화면 출력을 UTF-8로(한글, 특수 문자)
    start = time.time()
    ax.run(command, ax.log_path(log_name), 1800, env)
    seconds = time.time() - start
    if not os.path.isfile(out_path):
        raise RuntimeError(f"변환이 끝났는데 파일이 없음: {out_path}")
    size_mb = round(os.path.getsize(out_path) / 10 ** 6, 1)
    return {"path": out_path, "seconds": round(seconds, 1), "size_mb": size_mb, "skipped": False}


def convert_model_to_gguf(repo, out_path, log_name="convert_model.log"):
    """모델 하나(HF 형식)를 GGUF 파일로 바꿈(가중치는 bf16 그대로).

    입력
      repo: HF 저장소 이름(예: serving_utils.STUDENT_REPO) 또는 모델 폴더 경로(합친 모델 등)
      out_path: 만들 GGUF 파일 경로(예: ax.output_path("student_bf16.gguf"))
      log_name: results/logs에 남길 로그 파일 이름
    반환: 결과 dict(run_convert와 같음: path, seconds, size_mb, skipped)
    - 실행 명령: python convert_hf_to_gguf.py <모델 폴더> --outtype bf16 --outfile <GGUF>
    """
    arguments = [model_folder(repo), "--outtype", "bf16"]
    return run_convert("convert_hf_to_gguf.py", arguments, out_path, log_name)


def convert_adapter_to_gguf(adapter_dir, out_path, repo=None, log_name="convert_adapter.log"):
    """학습한 LoRA 어댑터 폴더를 GGUF 파일로 바꿈(llama-server에 --lora로 올릴 수 있게).

    입력
      adapter_dir: 어댑터 폴더(adapter_config.json, adapter_model.safetensors가 든 곳)
      out_path: 만들 GGUF 파일 경로(예: ax.output_path("adapter_sft.gguf"))
      repo: 어댑터를 학습할 때 쓴 원래 모델의 HF 저장소 이름(None이면 STUDENT_REPO)
      log_name: results/logs에 남길 로그 파일 이름
    반환: 결과 dict(run_convert와 같음: path, seconds, size_mb, skipped)
    - 실행 명령: python convert_lora_to_gguf.py <어댑터 폴더> --base <모델 폴더> --outtype f16
      --outfile <GGUF>
    """
    if repo is None:
        repo = STUDENT_REPO
    if not os.path.isfile(os.path.join(adapter_dir, "adapter_config.json")):
        raise FileNotFoundError(f"어댑터 폴더가 아님(adapter_config.json 없음): {adapter_dir}")
    arguments = [adapter_dir, "--base", model_folder(repo), "--outtype", "f16"]
    return run_convert("convert_lora_to_gguf.py", arguments, out_path, log_name)


def start_lora_server(base_gguf, adapters, log_name="lora-server.log"):
    """학생 모델 하나에 어댑터 여러 개를 올린 llama-server를 켜고 준비될 때까지 기다림.

    입력
      base_gguf: 원래 모델의 GGUF 파일 경로(convert_model_to_gguf가 만든 것)
      adapters: 어댑터 리스트, 원소 = {"name": 부를 이름, "path": 어댑터 GGUF 파일 경로}
                (빈 리스트면 어댑터 없이 원래 모델만 올림)
      log_name: results/logs에 남길 로그 파일 이름
    반환: 서버 정보 dict(launch_server의 키에 아래 키를 더함)
      model: 올린 모델 파일 이름
      adapters: 어댑터 이름 리스트(올린 순서 = 서버 안의 어댑터 번호 0, 1, 2, …)
      parallel: 슬롯 수
      ctx: 요청 하나의 컨텍스트 길이(토큰)
    - 서버 옵션
        --lora 파일: 어댑터 하나를 올림(여러 번 적으면 여러 개)
        --lora-init-without-apply: 올리기만 하고 기본으로는 적용하지 않음
    - 요청마다 쓸 어댑터는 chat(…, lora=lora_scales(server, 이름))으로 고름
    - 원래 모델은 한 번만 올라감: 어댑터 N개를 올려도 GPU 메모리는 어댑터 크기만큼만 늘어남
    - 다 쓰면 stop_server(반환값)로 끔, 중간에 멈춰도 프로그램이 끝날 때 자동으로 끔
    """
    total_ctx = LORA_CTX * LORA_PARALLEL
    extra_args = ["-c", str(total_ctx), "-np", str(LORA_PARALLEL), "--reasoning", "off",
                  "--no-webui"]
    names = []
    for adapter in adapters:
        extra_args.append("--lora")
        extra_args.append(adapter["path"])
        names.append(adapter["name"])
    if len(adapters) > 0:
        extra_args.append("--lora-init-without-apply")
    server = start_llama_server(base_gguf, LORA_PORT, extra_args, log_name)
    server["model"] = os.path.basename(base_gguf)
    server["adapters"] = names
    server["parallel"] = LORA_PARALLEL
    server["ctx"] = LORA_CTX
    return server


def lora_scales(server, name):
    """어댑터 이름 하나를 골라, 요청에 실을 scale 리스트를 만듦.

    입력
      server: start_lora_server가 돌려준 서버 dict
      name: 쓸 어댑터 이름("" 또는 "base"면 어댑터 없이 원래 모델만)
    반환: [{"id": 어댑터 번호, "scale": 1.0 또는 0.0}, …] — 고른 것만 1.0, 나머지는 0.0
    예: reply = serving_utils.chat(server["base_url"], messages, 48, 0.0, None,
                                   serving_utils.lora_scales(server, "sft"))
    - 없는 이름이면 ValueError
    """
    names = server["adapters"]
    if name != "" and name != "base" and name not in names:
        raise ValueError(f"없는 어댑터: {name} (올린 것: {names})")
    scales = []
    for index in range(len(names)):
        scale = 0.0
        if names[index] == name:
            scale = 1.0
        scales.append({"id": index, "scale": scale})
    return scales


# ---------- 도구를 쓰는 채팅 요청 ----------
def wire_messages(messages):
    """실습에서 쓰는 메시지 꼴을 서버가 받는 꼴(OpenAI 형식)로 바꿈(chat_tools가 부름).

    입력: messages: 메시지 리스트(이 파일 맨 위 '메시지 꼴')
    반환: 서버에 보낼 메시지 리스트(받은 리스트는 바꾸지 않음)
    - assistant의 tool_calls
        {"name", "arguments"} → {"id", "type", "function": {"name", "arguments": JSON 글}}
    - tool 메시지: 바로 앞 assistant가 부른 호출의 id를 순서대로 tool_call_id에 적음
    """
    wire = []
    waiting_ids = []   # 아직 결과가 붙지 않은 호출 id(먼저 부른 것부터)
    counter = 0
    for message in messages:
        role = message["role"]
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            waiting_ids = []
            for call in message["tool_calls"]:
                call_id = f"call_{counter}"
                counter = counter + 1
                waiting_ids.append(call_id)
                arguments = json.dumps(call.get("arguments", {}), ensure_ascii=False)
                function = {"name": str(call.get("name")), "arguments": arguments}
                calls.append({"id": call_id, "type": "function", "function": function})
            content = message.get("content")
            if content is None:
                content = ""
            wire.append({"role": "assistant", "content": content, "tool_calls": calls})
        elif role == "tool":
            call_id = "call_0"
            if len(waiting_ids) > 0:
                call_id = waiting_ids[0]
                waiting_ids = waiting_ids[1:]   # 슬라이스 [1:] = 맨 앞 하나를 뺀 나머지
            content = str(message["content"])
            wire.append({"role": "tool", "tool_call_id": call_id, "content": content})
        else:
            wire.append({"role": role, "content": message["content"]})
    return wire


def read_tool_calls(message):
    """서버 응답의 tool_calls를 실습에서 쓰는 꼴로 바꿈(chat_tools가 부름).

    입력: message: 응답의 choices[0]["message"]
    반환: 결과 dict
      tool_calls: [{"name": 도구 이름, "arguments": 인자 dict}] (없으면 빈 리스트)
      parse_errors: 인자를 JSON으로 읽지 못한 호출 수
    """
    calls = []
    errors = 0
    raw_calls = message.get("tool_calls")
    if not raw_calls:
        raw_calls = []
    for raw in raw_calls:
        function = raw.get("function", {})
        arguments = function.get("arguments", "{}")
        if isinstance(arguments, str):   # 인자는 JSON 글로 옴 → dict로 바꿈
            try:
                arguments = json.loads(arguments)
            except ValueError:
                errors = errors + 1
                continue
        calls.append({"name": function.get("name", ""), "arguments": arguments})
    return {"tool_calls": calls, "parse_errors": errors}


def chat_tools(base_url, messages, tools=None, max_tokens=256, temperature=0.0, seed=None):
    """도구 목록과 함께 채팅 요청 1건을 보내고, 답 글과 도구 호출을 나눠 받음.

    입력
      base_url: 서버 주소(예: server["base_url"])
      messages: 메시지 리스트(이 파일 맨 위 '메시지 꼴')
      tools: 도구 스키마 리스트(OpenAI tools 형식, 없으면 None)
      max_tokens: 답의 최대 토큰 수
      temperature: 0이면 같은 질문에 같은 답, 0보다 크면 실행마다 달라질 수 있음
      seed: 난수의 출발값(정수, None이면 서버가 정함)
            temperature가 0보다 클 때 같은 결과를 다시 얻으려고 씀
    반환: 결과 dict
      text: 답 글(앞뒤 공백 제거, 도구만 불렀으면 "")
      tool_calls: [{"name": 도구 이름, "arguments": 인자 dict}] (부르지 않았으면 빈 리스트)
      prompt_tokens: 프롬프트 토큰 수
      completion_tokens: 생성한 토큰 수
      seconds: 걸린 시간(초)
      finish_reason: 끝난 이유("stop", "tool_calls", "length", 오류면 "error")
      parse_errors: 도구 호출을 읽지 못한 횟수(0이면 정상)
      error: 오류 종류("" = 정상, "context_overflow" = 프롬프트가 컨텍스트 길이를 넘음)
    - 컨텍스트 길이를 넘은 요청은 멈추지 않고 error에 적어 돌려줌(prompt_tokens = 넘은 프롬프트 길이)
    - 그 밖에 서버가 200이 아닌 응답을 주면 RuntimeError
    """
    body = {
        "messages": wire_messages(messages),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": TOP_P,
        "chat_template_kwargs": NO_THINK,   # 생각 출력 끔
    }
    if tools:
        body["tools"] = tools
    if seed is not None:
        body["seed"] = seed
    result = post_chat(base_url, body)
    reply = {"text": "", "tool_calls": [], "prompt_tokens": 0, "completion_tokens": 0,
             "seconds": result["seconds"], "finish_reason": "error", "parse_errors": 0,
             "error": ""}
    data = result["data"]
    if result["status"] != 200:
        error = data.get("error", {})
        if not isinstance(error, dict):
            error = {}
        if error.get("type") == "exceed_context_size_error":   # 프롬프트가 컨텍스트 길이를 넘음
            reply["error"] = "context_overflow"
            reply["prompt_tokens"] = error.get("n_prompt_tokens", 0)
            return reply
        message_text = str(error.get("message", ""))
        if "parse" in message_text.lower():   # 모델이 쓴 도구 호출 글을 서버가 읽지 못함
            reply["parse_errors"] = 1
            return reply
        raise RuntimeError(f"LLM 서버 오류 응답 {result['status']}: {result['detail']}")
    choice = data["choices"][0]
    message = choice["message"]
    text = message.get("content")
    if text is None:   # 도구만 부른 응답
        text = ""
    parsed = read_tool_calls(message)
    reply["text"] = text.strip()
    reply["tool_calls"] = parsed["tool_calls"]
    reply["parse_errors"] = parsed["parse_errors"]
    if len(parsed["tool_calls"]) == 0 and "<tool_call>" in text:   # 호출 표시가 글로 남음
        reply["parse_errors"] = reply["parse_errors"] + 1
    usage = data.get("usage", {})
    reply["prompt_tokens"] = usage.get("prompt_tokens", 0)
    reply["completion_tokens"] = usage.get("completion_tokens", 0)
    reply["finish_reason"] = choice.get("finish_reason", "")
    return reply


# ---------- 자가 점검 ----------
def self_check():
    """서버 켜기 → 채팅 1건 → 도구 호출 1건 → 끄기를 차례로 해 보고 값을 화면에 냄.

    입력: 없음
    반환: 없음
    """
    messages = [{"role": "user", "content": "대한민국의 수도는 어디인가? 한 단어로 답하라."}]
    before = ax.gpu_mem_used_mib()
    server = start_llm_server("self_check_llm.log")
    after = ax.gpu_mem_used_mib()
    startup = server["startup_sec"]
    # {startup:.1f} = 소수 첫째 자리까지 표시
    print(f"서버 준비: {server['base_url']}, {startup:.1f}초, 모델 {server['model']}")
    print(f"GPU 메모리: 켜기 전 {before} MiB → 켠 뒤 {after} MiB")
    answer = chat(server["base_url"], messages, 32)
    print("채팅:", answer)
    properties = {"expression": {"type": "string", "description": "계산식"}}
    parameters = {"type": "object", "properties": properties, "required": ["expression"]}
    function = {"name": "calculate", "description": "사칙연산 식을 계산함. 예: 12*3+5",
                "parameters": parameters}
    tools = [{"type": "function", "function": function}]
    question = [{"role": "user", "content": "calculate 도구로 17 곱하기 23을 계산해 줘."}]
    first = chat_tools(server["base_url"], question, tools, 128)
    print("도구 호출:", first)
    assert answer["text"] != "", "채팅 답이 비어 있음"
    assert len(first["tool_calls"]) > 0, "도구 호출이 오지 않음"
    question.append({"role": "assistant", "content": first["text"],
                     "tool_calls": first["tool_calls"]})
    question.append({"role": "tool", "name": "calculate", "content": "391"})
    second = chat_tools(server["base_url"], question, tools, 128)
    print("결과를 넣은 뒤:", second)
    stop_server(server)
    assert first["tool_calls"][0]["name"] == "calculate", "calculate가 아닌 도구를 부름"
    assert "391" in second["text"], "도구 결과가 답에 들어 있지 않음"
    print("[PASS] serving_utils")


atexit.register(stop_all_servers)    # 프로그램이 끝날 때 남은 서버를 끔

# 이 파일을 직접 실행했을 때만 자가 점검을 함 (다른 파일에서 import하면 실행하지 않음)
if __name__ == "__main__":
    self_check()
