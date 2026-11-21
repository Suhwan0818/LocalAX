"""M5 서빙 엔진 실습(ex01~ex04, ex06, vLLM, llama-server, SGLang) 도우미

- 실습 파일은 이 모듈을 통째로 불러 씀: import serving_utils → serving_utils.함수이름(...)
- 하는 일
  - 결과 폴더
  - 환경 변수 읽기
  - llama-server 찾기 / 켜기 / 끄기
  - GGUF 경로 찾기
  - vLLM 찾기 / 켜기
  - 동시 요청(스레드)
  - 스트리밍 줄 풀기
  - 로그 숫자 꺼내기
  - CSV 저장
- 실행 파일 위치(Linux/RunPod)
  - llama-server: 환경 변수 LLAMA_SERVER > LLAMA_CPP_DIR > /workspace/llama.cpp/build/bin
    > /root/llama.cpp/build/bin > PATH
  - vLLM: 환경 변수 VLLM_VENV(기본 /root/venvs/vllm, setup_vllm.sh가 만듦)의 bin/vllm > PATH
- 모델 캐시: 환경 변수 HF_HOME(RunPod: /root/hf) — 코드에 적어 두지 않음
- 약속
  - 경로는 모두 문자열
  - 값을 여러 개 돌려줄 때는 dict 하나
  - 서버는 start_ / stop_server 한 쌍
  - 실습이 중간에 멈춰도 이 모듈이 켠 서버는 프로그램이 끝날 때 자동으로 끔(atexit)

기호
  GGUF: llama.cpp 모델 파일 형식
  HF: Hugging Face
  venv: 파이썬 가상환경
  PATH: 실행 파일을 찾는 폴더 목록
  /health: 서버 준비 상태 확인 주소(준비되면 200)
  CSV: 쉼표로 칸을 나눈 표 파일
  스트리밍: 답을 조각조각 흘려 보내는 응답 방식
  스레드: 한 프로그램 안에서 동시에 도는 실행 줄기
  동시성 C: 동시에 진행 중인 요청 수
"""

import atexit
import csv
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

import requests

# 모델 캐시는 컨테이너 디스크(/root/hf)에 둠: 받는 곳(tools_fetch)과 읽는 곳(실습)이 같은 폴더를 보게 함
# HF_HOME이 없거나 볼륨(/workspace) 아래면 /root/hf로 바꿈 (huggingface_hub를 불러오기 전에 정해야 함)
if os.name == "posix" and os.access("/root", os.W_OK):   # RunPod(root 계정)일 때만
    home_on_volume = os.environ.get("HF_HOME", "/workspace").startswith("/workspace")   # 없을 때도 바꿈
    hub_on_volume = os.environ.get("HF_HUB_CACHE", "").startswith("/workspace")
    if home_on_volume or hub_on_volume:
        os.environ["HF_HOME"] = os.environ.get("AXLAB_HF_HOME", "/root/hf")
        os.environ["HF_HUB_CACHE"] = os.path.join(os.environ["HF_HOME"], "hub")

from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))    # 이 파일이 있는 폴더(week4)
RESULTS = os.path.join(HERE, "results")              # 결과 폴더(json, csv, png)
LOGS = os.path.join(RESULTS, "logs")                 # 로그 폴더(서버 기동 로그, pid 파일)
LLAMA_DIRS = ["/workspace/llama.cpp/build/bin", "/root/llama.cpp/build/bin"]   # 볼륨 빌드, 컨테이너 디스크 빌드
VLLM_VENV_DEFAULT = "/root/venvs/vllm"               # setup_vllm.sh가 vLLM을 설치하는 venv
RUNNING_SERVERS = []                                 # 이 모듈이 켠 서버 목록 → 프로그램이 끝날 때 끔
STATE = {"exit_handlers": False}                     # 종료 신호 처리를 이미 걸었는지


# ---------- 화면, 환경 변수, 경로 ----------
def use_utf8_output():
    """화면 출력을 UTF-8로 맞추고 한 줄씩 바로 내보냄.

    입력: 없음
    반환: 없음
    - UTF-8: 로캘이 C/POSIX인 컨테이너에서도 한글이 깨지지 않게
    - 한 줄씩 바로: 출력을 파일이나 tee로 넘겨도 진행 상황이 끝날 때 몰아서 나오지 않게
    """
    for stream in [sys.stdout, sys.stderr]:
        try:
            stream.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:   # 출력이 다른 곳으로 바뀌어 있어 못 바꾸면 그대로 둠
            pass


def env_or_default(name, default):
    """환경 변수 값을 읽음, 없거나 비어 있으면 기본값을 씀.

    입력
      name: 환경 변수 이름
      default: 기본값(문자열)
    반환: 문자열
    예: env_or_default("VRAM_GB", "24") → 환경 변수 VRAM_GB가 없으면 "24"
    """
    if name in os.environ:
        if os.environ[name] != "":
            return os.environ[name]
    return default


def int_list_from_env(name, default):
    """환경 변수("1,4,8" 꼴)를 정수 리스트로 읽음, 없으면 기본 리스트를 씀.

    입력
      name: 환경 변수 이름
      default: 기본 리스트
    반환: 정수 리스트
    예: M5_LEVELS=1,4,8 이면 int_list_from_env("M5_LEVELS", [1, 2]) → [1, 4, 8]
    """
    text = env_or_default(name, "")
    if text == "":
        return default
    numbers = []
    for part in text.split(","):   # 쉼표로 나눈 조각마다 정수로 바꿈
        part = part.strip()
        if part != "":
            numbers.append(int(part))
    return numbers


def result_path(file_name):
    """results 폴더 안의 파일 경로를 만듦(폴더가 없으면 먼저 만듦).

    입력: file_name: 파일 이름(예: "ex04_batching_sim.json")
    반환: 경로(문자열)
    """
    os.makedirs(RESULTS, exist_ok=True)
    return os.path.join(RESULTS, file_name)


def log_path(file_name):
    """results/logs 폴더 안의 파일 경로를 만듦(폴더가 없으면 먼저 만듦).

    입력: file_name: 로그 파일 이름(예: "ex02_1.log")
    반환: 경로(문자열)
    """
    os.makedirs(LOGS, exist_ok=True)
    return os.path.join(LOGS, file_name)


def server_root(base_url):
    """서버 주소 끝의 "/" 와 "/v1"을 떼어 냄.

    입력: base_url: 서버 주소(예: "http://127.0.0.1:9500/v1")
    반환: 주소(문자열, 예: "http://127.0.0.1:9500")
    """
    url = base_url.strip()
    while url.endswith("/"):
        url = url[:-1]
    if url.endswith("/v1"):
        url = url[:-3]
    return url


# ---------- 모델 파일 ----------
def find_gguf(repo, filename):
    """HF 캐시에서 GGUF 파일 경로를 찾음, 캐시에 없으면 내려받음.

    입력
      repo: HF 저장소 이름(예: "Qwen/Qwen3-8B-GGUF")
      filename: GGUF 파일 이름
    반환: 파일 경로(문자열)
    """
    try:
        return hf_hub_download(repo, filename, local_files_only=True)   # 캐시만 봄(네트워크 없이)
    except Exception:   # 캐시에 없음 → 내려받음(처음 한 번)
        print(f"[안내] 캐시에 없어 내려받음: {repo}, {filename}", flush=True)
        return hf_hub_download(repo, filename)


# ---------- 서버 공통 ----------
def port_in_use(port):
    """127.0.0.1의 포트에 이미 접속되는 프로그램이 있는지 확인.

    입력: port: 포트 번호
    반환: True(사용 중) / False(비어 있음)
    """
    connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    connection.settimeout(0.5)
    code = connection.connect_ex(("127.0.0.1", port))   # 0이면 접속 성공 = 누군가 쓰는 중
    connection.close()
    return code == 0


def is_ready(base_url):
    """서버의 /health가 200(준비 완료)인지 확인.

    입력: base_url: 서버 주소(예: "http://127.0.0.1:9550")
    반환: True(준비됨) / False(응답 없음, 아직 모델을 올리는 중)
    """
    try:
        response = requests.get(base_url + "/health", timeout=2)
    except requests.RequestException:   # 접속 실패 = 아직 안 뜸
        return False
    return response.status_code == 200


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
    return "\n".join(lines[-count:])


def log_cause(path, count=3):
    """로그에서 실패 원인으로 보이는 줄을 찾음(마지막 줄들은 겉 오류만 보여 줄 때가 많음).

    입력
      path: 로그 파일 경로
      count: 최대 줄 수
    반환
      원인 후보 줄(문자열, 'Error' 또는 ' ERROR '가 든 줄 중 마지막 count개)
      없거나 파일을 못 읽으면 ""
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().split("\n")
    except OSError:
        return ""
    found = []
    for line in lines:
        if "Engine core initialization failed" in line:   # 겉 오류(원인은 위에 있다는 안내)는 뺌
            continue
        if " ERROR " in line or "Error:" in line:
            if line not in found:
                found.append(line)
    return "\n".join(found[-count:])


def launch_server(name, command, port, log_name, timeout, stop_timeout, env=None):
    """서버 명령을 백그라운드로 실행하고 /health가 준비될 때까지 기다림(start_… 함수가 부름).

    입력
      name: 서버 이름(오류 문구용)
      command: 실행할 명령 리스트
      port: 포트 번호
      log_name: results/logs에 남길 로그 파일 이름
      timeout: 준비를 기다릴 최대 시간(초)
      stop_timeout: 끌 때 스스로 끝나기를 기다릴 시간(초)
      env: 서버에 넘길 환경 변수 dict (None이면 지금 환경 그대로)
    반환: 서버 정보 dict
      name
      base_url(예: http://127.0.0.1:9550)
      port
      startup_sec(준비까지 걸린 초)
      log_path(로그 파일 경로)
      command(실행한 명령 리스트)
      reused(False = 이 모듈이 켠 서버)
      process(서버 프로세스)
      log_file(열어 둔 로그 파일)
      stop_timeout
    """
    path = log_path(log_name)
    log_file = open(path, "w", encoding="utf-8", errors="replace")
    log_file.write("CMD: " + " ".join(command) + "\n")   # 로그 첫 줄에 실행한 명령을 남김
    log_file.flush()
    # start_new_session: 새 세션으로 띄워 터미널 Ctrl+C가 서버에 바로 가지 않게 함(끄기는 stop_server가 함)
    process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT,
                               start_new_session=True, env=env)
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
            cause = log_cause(path)
            if cause != "":
                message = message + "\n--- 원인으로 보이는 줄 ---\n" + cause
            raise RuntimeError(message)
        if time.time() - start > timeout:
            stop_server(server)
            raise TimeoutError(f"{name}(:{port})가 {timeout}초 안에 준비되지 않음, 로그: {path}")
        time.sleep(0.5)
    server["startup_sec"] = time.time() - start
    return server


def stop_server(server):
    """start_llama_server, start_vllm_server가 돌려준 서버를 끔.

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
    for name in ["SIGTERM", "SIGHUP"]:   # kill, 터미널 닫힘
        if hasattr(signal, name):   # 그 신호가 없는 운영체제에서는 건너뜀
            try:
                signal.signal(getattr(signal, name), exit_on_signal)
            except ValueError:   # 메인 스레드가 아니면 걸 수 없음 → 그대로 둠
                pass


# ---------- llama-server ----------
def find_llama_server():
    """llama-server 실행 파일을 찾음.

    입력: 없음
    반환
      실행 파일 경로(문자열)
      못 찾으면 FileNotFoundError
    - 찾는 순서: 환경 변수 LLAMA_SERVER(파일 경로) → LLAMA_CPP_DIR(폴더)
      → /workspace/llama.cpp/build/bin → /root/llama.cpp/build/bin → PATH
    """
    direct = env_or_default("LLAMA_SERVER", "")
    if direct != "":
        if os.path.exists(direct):
            return direct
    folders = [env_or_default("LLAMA_CPP_DIR", "")]
    for folder in LLAMA_DIRS:   # 볼륨 빌드 → 컨테이너 디스크 빌드 순
        folders.append(folder)
    for folder in folders:
        if folder != "":
            candidate = os.path.join(folder, "llama-server")
            if os.path.isfile(candidate):
                return candidate
    found = shutil.which("llama-server")
    if found:
        return found
    raise FileNotFoundError(
        "llama-server를 찾지 못함 → echo $LLAMA_CPP_DIR 확인, "
        "없으면 bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh 다시 실행")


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
    if port_in_use(port):
        raise RuntimeError(
            f"포트 {port}를 이미 다른 프로그램이 쓰는 중 → 남은 서버 정리: pkill -f llama-server "
            f"(확인: ss -ltnp | grep :{port})")
    command = [find_llama_server(), "-m", model_path, "--port", str(port),
               "--host", "127.0.0.1", "-ngl", "99"]   # -ngl 99: 모든 층을 GPU에 올림
    for option in extra_args:
        command.append(str(option))
    return launch_server("llama-server", command, port, log_name, 180, 20)


# ---------- vLLM ----------
def find_vllm():
    """vLLM 실행 파일(vllm)을 찾음.

    입력: 없음
    반환
      실행 파일 경로(문자열)
      없으면 ""(Linux가 아니어도 "")
    - 찾는 순서: 환경 변수 VLLM_VENV(기본 /root/venvs/vllm)의 bin/vllm → PATH
    """
    if not sys.platform.startswith("linux"):   # vLLM은 Linux에서만 실행
        return ""
    venv = env_or_default("VLLM_VENV", VLLM_VENV_DEFAULT)
    candidate = os.path.join(venv, "bin", "vllm")
    if os.path.isfile(candidate):
        return candidate
    found = shutil.which("vllm")
    if found:
        return found
    return ""


def start_vllm_server(command, port, log_name="vllm-server.log", timeout=900):
    """vLLM 서버를 준비함: 이미 떠 있으면 그대로 쓰고, 없으면 켜서 준비될 때까지 기다림.

    입력
      command: ["vllm", "serve", 모델, 옵션…] 꼴의 명령 리스트
      port: 포트 번호
      log_name: 로그 파일 이름
      timeout: 준비를 기다릴 최대 시간(초, 첫 기동은 수 분)
    반환: 서버 정보 dict(launch_server와 같은 키)
      - reused가 True면 start_vllm_server.sh 등으로 이미 켜 둔 서버 → stop_server가 끄지 않음
    - 켤 때는 command의 첫 칸("vllm")을 find_vllm()이 찾은 실행 파일 경로로 바꿔 실행
    """
    base_url = f"http://127.0.0.1:{port}"
    if port_in_use(port):   # 누군가 이미 이 포트를 씀 → 준비될 때까지 기다렸다가 그대로 씀
        print(f"[안내] :{port}에 이미 서버가 있음 → 새로 켜지 않고 그 서버를 씀", flush=True)
        waited = wait_ready(base_url, timeout)
        return {
            "name": "vllm",
            "base_url": base_url,
            "port": port,
            "startup_sec": waited,
            "log_path": log_path(log_name),
            "command": command,
            "reused": True,
        }
    executable = find_vllm()
    if executable == "":
        raise FileNotFoundError("vLLM 실행 파일이 없음 → bash setup_vllm.sh 로 설치(Linux)")
    full_command = [executable]
    for i in range(1, len(command)):   # 첫 칸("vllm")만 실행 파일 경로로 바꿈
        full_command.append(command[i])
    # vLLM이 실행 중에 부르는 도구(커널 빌드용 ninja 등)를 그 venv에서 찾게 함
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(executable) + os.pathsep + env.get("PATH", "")
    return launch_server("vllm", full_command, port, log_name, timeout, 60, env)


# ---------- 동시 요청(스레드) ----------
def request_worker(request_function, base_url, model, prompts, results, shared):
    """스레드 하나가 하는 일: 남은 프롬프트를 하나씩 가져가 요청하고 결과를 제자리에 적음.

    입력
      request_function, base_url, model, prompts: run_concurrent_requests와 같음
      results: 결과를 적을 리스트(prompts와 같은 길이)
      shared: {"next": 다음 순번, "lock": 자물쇠}
    반환: 없음
    """
    while True:
        shared["lock"].acquire()   # 순번을 고르는 동안은 한 스레드만 들어옴
        index = shared["next"]
        shared["next"] = index + 1
        shared["lock"].release()
        if index >= len(prompts):   # 남은 요청 없음 → 이 스레드는 끝
            return
        try:
            results[index] = request_function(base_url, model, prompts[index])
        except NotImplementedError as error:   # 아직 구현하지 않은 함수 → 숨기지 않고 그대로 알림
            shared["not_impl_error"] = error
            return
        except Exception as error:   # 실패는 지연 분포에 섞지 않고 성공 수로 따로 셈
            results[index] = {"ok": False, "err": repr(error)[:120]}


def run_concurrent_requests(request_function, base_url, model, prompts, concurrency):
    """요청 함수를 스레드 여러 개로 동시에 실행(동시에 진행되는 요청 수 = concurrency).

    입력
      request_function: 요청 1건을 보내는 함수 — request_function(base_url, model, prompt)로 불림
      base_url, model: 요청 함수에 그대로 넘길 값
      prompts: 프롬프트 리스트(1개 = 요청 1건)
      concurrency: 동시성 C(스레드 수)
    반환
      결과 리스트(prompts와 같은 순서, 칸마다 요청 함수가 돌려준 dict)
      요청 함수 안에서 오류가 나면 그 칸은 {"ok": False, "err": 오류 설명}
    - 스레드 C개가 프롬프트를 앞에서부터 하나씩 가져가고, 끝나면 바로 다음 것을 가져감
      → 요청이 남아 있는 동안 서버에는 늘 C건이 동시에 걸려 있음
    """
    results = []
    for prompt in prompts:   # 결과 칸을 요청 수만큼 미리 만듦
        results.append(None)
    shared = {"next": 0, "lock": threading.Lock(), "not_impl_error": None}
    threads = []
    for number in range(min(concurrency, len(prompts))):
        thread = threading.Thread(
            target=request_worker,
            args=(request_function, base_url, model, prompts, results, shared),
            daemon=True)
        thread.start()
        threads.append(thread)
    for thread in threads:   # 모든 스레드가 끝날 때까지 기다림
        thread.join()
    if shared["not_impl_error"] is not None:   # 요청 함수가 아직 구현 전 → 그 오류를 그대로 올림
        raise shared["not_impl_error"]
    failed = 0
    first_error = ""
    for result in results:
        if not isinstance(result, dict) or "ok" not in result:
            raise RuntimeError(
                '요청 함수는 {"ok": True 또는 False, ...} 꼴의 dict를 돌려줘야 함, 받은 값: '
                + repr(result)[:80])
        if not result["ok"]:
            failed = failed + 1
            if first_error == "" and "err" in result:
                first_error = result["err"]
    if failed > 0:
        print(f"[경고] 요청 {len(results)}건 중 {failed}건 실패, 첫 오류: {first_error}", flush=True)
    return results


def stream_text(raw_line):
    """스트리밍 응답 한 줄에 실린 새 글자 조각을 꺼냄.

    입력: raw_line: response.iter_lines()가 준 한 줄
          줄의 모양: data: {"choices": [{"delta": {"content": "글자"}}], ...}
    반환
      글자 조각(문자열)
      글자가 없는 줄이면 ""(빈 줄, 역할만 든 첫 조각, 사용량 조각, 끝 표시 data: [DONE])
    - 답변 글자(content)가 없으면 생각 글자(reasoning_content, reasoning)를 봄
    - 서버가 오류를 흘려 보낸 줄이면 RuntimeError
    """
    line = raw_line
    if isinstance(raw_line, bytes):   # 바이트로 온 줄은 글자로 바꿈
        line = raw_line.decode("utf-8", errors="replace")
    line = line.strip()
    if not line.startswith("data:"):
        return ""
    payload = line[5:].strip()   # "data:" 5글자 뒤가 내용
    if payload == "" or payload == "[DONE]":
        return ""
    try:
        chunk = json.loads(payload)
    except ValueError:   # JSON이 아닌 줄
        return ""
    if not isinstance(chunk, dict):
        return ""
    if "error" in chunk:
        raise RuntimeError("서버 오류 응답: " + str(chunk["error"])[:200])
    if "choices" not in chunk:
        return ""
    choices = chunk["choices"]
    if not choices:   # 빈 리스트 → 사용량만 든 조각
        return ""
    if "delta" not in choices[0]:
        return ""
    delta = choices[0]["delta"]
    if not isinstance(delta, dict):
        return ""
    for key in ["content", "reasoning_content", "reasoning"]:
        if key in delta:
            if delta[key]:   # None, ""가 아닌 글자
                return delta[key]
    return ""


# ---------- 글자와 표 ----------
def number_after(text, marker):
    """글에서 표시 글자 바로 뒤에 나오는 숫자를 글자로 꺼냄(로그에서 숫자 읽기용).

    입력
      text: 찾을 글 전체(예: 기동 로그)
      marker: 숫자 앞에 오는 표시 글자
    반환
      숫자 글자(천 단위 쉼표는 뺌)
      marker가 없거나 바로 뒤에 숫자가 없으면 ""
    예: number_after("GPU KV cache size: 42,368 tokens", "GPU KV cache size:") → "42368"
        number_after("tokens per request: 5.17x", "tokens per request:") → "5.17"
    """
    position = text.find(marker)   # marker가 처음 나오는 위치(없으면 -1)
    if position < 0:
        return ""
    index = position + len(marker)   # marker 바로 뒤 글자부터 봄
    while index < len(text) and text[index] == " ":   # 사이 공백은 건너뜀
        index = index + 1
    digits = ""
    while index < len(text) and text[index] in "0123456789.,":   # 숫자, 소수점, 쉼표가 이어지는 동안
        if text[index] != ",":   # 천 단위 쉼표는 버림
            digits = digits + text[index]
        index = index + 1
    while digits.endswith("."):   # 문장 끝 마침표가 붙어 왔으면 뗌
        digits = digits[:-1]
    return digits


def write_csv(path, rows):
    """dict 리스트를 CSV 파일로 저장(첫 줄 = 열 이름 = 첫 행의 키 순서).

    입력
      path: 저장할 경로
      rows: 행 리스트(행 = dict 하나, 모든 행의 키가 같아야 함)
    반환: 없음
    - 값이 None인 칸은 빈칸으로 저장됨
    """
    columns = []
    for key in rows[0]:
        columns.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


use_utf8_output()                    # 이 모듈을 불러오면 한글 출력부터 맞춤
os.makedirs(LOGS, exist_ok=True)     # results, results/logs 폴더 준비
atexit.register(stop_all_servers)    # 프로그램이 끝날 때 남은 서버를 끔
