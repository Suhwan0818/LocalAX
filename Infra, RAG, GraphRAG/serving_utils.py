"""수업 5 실습 LLM 서버 도우미: llama-server 찾기, 켜기, 끄기, 채팅 요청, 스트리밍 요청, 동시 실행(스레드)

- 실습 파일은 이 모듈을 통째로 불러 씀: import serving_utils → serving_utils.함수이름(...)
- 생성 LLM은 llama-server(GGUF)를 켜고 OpenAI 호환 HTTP로 부름
  - 기본 모델: unsloth/Qwen3.5-4B-GGUF 의 Qwen3.5-4B-Q4_K_M.gguf
  - 기본 포트: 9560
  - 생각(thinking) 출력은 끔
- 환경 변수(선택)
    AX_LLM_REPO      HF 저장소 이름
    AX_LLM_FILE      GGUF 파일 이름
    AX_LLM_PORT      포트(기본 9560)
    AX_LLM_CTX       요청 하나가 쓸 수 있는 컨텍스트 길이(기본 8192 토큰)
    AX_LLM_PARALLEL  동시에 처리할 요청 수(기본 1)
                     1이면 같은 질문에 늘 같은 답, 4로 올리면 빨라지지만 답이 실행마다 조금 달라질 수 있음
    AX_LLM_BASE_URL  이미 켜 둔 서버 주소(있으면 새로 켜지 않고 그 서버를 씀)
- 실행 파일 위치
  - 환경 변수 LLAMA_SERVER(파일 경로) > LLAMA_CPP_DIR(폴더)
    > /workspace/llama.cpp/build/bin > /root/llama.cpp/build/bin
    > (Windows) 상위 폴더의 _shared/bin/llama-* > PATH
- 모델 캐시: 환경 변수 HF_HOME(RunPod: /root/hf) — 코드에 적어 두지 않음
- 약속
  - 경로는 모두 문자열
  - 값을 여러 개 돌려줄 때는 dict 하나
  - 서버는 start_ / stop_server 한 쌍
  - 실습이 중간에 멈춰도 이 모듈이 켠 서버는 프로그램이 끝날 때 자동으로 끔(atexit)

기호
  GGUF: llama.cpp 모델 파일 형식
  HF: Hugging Face
  PATH: 실행 파일을 찾는 폴더 목록
  /health: 서버 준비 상태 확인 주소(준비되면 200)
  스트리밍: 답을 조각조각 흘려 보내는 응답 방식
  TTFT: 첫 글자 조각이 올 때까지의 시간
  스레드: 한 프로그램 안에서 동시에 도는 실행 줄기
  슬롯: llama-server가 요청 하나를 처리하는 자리(-np 로 개수를 정함)
  ctx: 컨텍스트 길이(토큰)
자가 점검: pyc serving_utils.py   (서버 켜기 → 채팅 1건 → 스트리밍 1건 → 끄기)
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

from huggingface_hub import hf_hub_download

HERE = ax.HERE                                       # 이 파일이 있는 폴더(week5)
RESULTS = ax.RESULTS                                 # 결과 폴더
LOGS = ax.LOGS                                       # 로그 폴더(서버 기동 로그)
LLAMA_DIRS = ["/workspace/llama.cpp/build/bin", "/root/llama.cpp/build/bin"]   # 볼륨 빌드, 컨테이너 디스크 빌드
LLM_REPO = ax.env_or_default("AX_LLM_REPO", "unsloth/Qwen3.5-4B-GGUF")     # 생성 LLM의 HF 저장소
LLM_FILE = ax.env_or_default("AX_LLM_FILE", "Qwen3.5-4B-Q4_K_M.gguf")      # 그 안의 GGUF 파일
LLM_PORT = int(ax.env_or_default("AX_LLM_PORT", "9560"))                   # llama-server 포트
LLM_CTX = int(ax.env_or_default("AX_LLM_CTX", "8192"))                     # 요청 하나의 컨텍스트 길이
LLM_PARALLEL = int(ax.env_or_default("AX_LLM_PARALLEL", "1"))              # 슬롯 수(동시 요청 수)
NO_THINK = {"enable_thinking": False}                # 채팅 템플릿에 넘기는 값: 생각 출력 끔
RUNNING_SERVERS = []                                 # 이 모듈이 켠 서버 목록 → 프로그램이 끝날 때 끔
STATE = {"exit_handlers": False}                     # 종료 신호 처리를 이미 걸었는지


# ---------- 주소, 모델 파일 ----------
def server_root(base_url):
    """서버 주소 끝의 "/" 와 "/v1"을 떼어 냄.

    입력: base_url: 서버 주소(예: "http://127.0.0.1:9560/v1")
    반환: 주소(문자열, 예: "http://127.0.0.1:9560")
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
def windows_llama_dirs():
    """Windows PC에서 llama.cpp 실행 파일 폴더 후보를 찾음(상위 폴더의 _shared/bin/llama-*).

    입력: 없음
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
                if name.startswith("llama-"):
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

    입력: base_url: 서버 주소(예: "http://127.0.0.1:9560")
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
      base_url(예: http://127.0.0.1:9560)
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


def start_llm_server(log_name="llm-server.log"):
    """실습용 생성 LLM 서버(llama-server)를 켜고 준비될 때까지 기다림.

    입력: log_name: results/logs에 남길 로그 파일 이름
    반환: 서버 정보 dict(launch_server의 키에 아래 키를 더함)
      model: 올린 모델 이름(GGUF 파일 이름)
      parallel: 슬롯 수(동시에 처리하는 요청 수)
    - 모델, 포트, 컨텍스트 길이, 슬롯 수는 이 파일 맨 위의 LLM_… 값(환경 변수로 바꿀 수 있음)
    - 서버 옵션
        -c: 전체 컨텍스트 길이 = 요청 하나의 길이 × 슬롯 수
        -np: 슬롯 수
        --reasoning off: 생각(thinking) 출력 끔
        --no-webui: 웹 화면 끔
    - 환경 변수 AX_LLM_BASE_URL이 있으면 새로 켜지 않고 그 서버를 씀(reused = True)
    - 다 쓰면 stop_server(반환값)로 끔, 중간에 멈춰도 프로그램이 끝날 때 자동으로 끔
    """
    reuse_url = ax.env_or_default("AX_LLM_BASE_URL", "")
    if reuse_url != "":   # 이미 켜 둔 서버를 그대로 씀
        base_url = server_root(reuse_url)
        waited = wait_ready(base_url, 180)
        print(f"[안내] 이미 켜 둔 LLM 서버를 씀: {base_url}", flush=True)
        return {"name": "llama-server", "base_url": base_url, "port": None,
                "startup_sec": waited, "log_path": "", "command": [], "reused": True,
                "model": LLM_FILE, "parallel": LLM_PARALLEL}
    model_path = find_gguf(LLM_REPO, LLM_FILE)
    total_ctx = LLM_CTX * LLM_PARALLEL   # 슬롯마다 LLM_CTX 토큰씩 나눠 씀
    extra_args = ["-c", str(total_ctx), "-np", str(LLM_PARALLEL),
                  "--reasoning", "off", "--no-webui"]
    server = start_llama_server(model_path, LLM_PORT, extra_args, log_name)
    server["model"] = LLM_FILE
    server["parallel"] = LLM_PARALLEL
    return server


# ---------- 채팅 요청 ----------
def chat(base_url, messages, max_tokens=256, temperature=0.0):
    """채팅 요청 1건을 보내고 답 전체를 한 번에 받음.

    입력
      base_url: 서버 주소(예: server["base_url"])
      messages: 메시지 리스트(예: [{"role": "user", "content": "안녕"}])
      max_tokens: 답의 최대 토큰 수
      temperature: 0이면 늘 가장 확률 높은 토큰을 고름(같은 질문에 같은 답)
    반환: 결과 dict
      text: 답 문자열(앞뒤 공백 제거)
      prompt_tokens: 프롬프트 토큰 수
      completion_tokens: 생성한 토큰 수
      seconds: 걸린 시간(초)
      finish_reason: 끝난 이유("stop" = 스스로 끝냄, "length" = max_tokens에 닿음)
    - 서버가 200이 아닌 응답을 주면 RuntimeError(응답 본문 앞부분 포함)
    """
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": NO_THINK,   # 생각 출력 끔
    }
    url = server_root(base_url) + "/v1/chat/completions"
    start = time.time()
    response = requests.post(url, json=body, timeout=600)
    seconds = time.time() - start
    if response.status_code != 200:
        detail = response.text[:300]
        raise RuntimeError(f"LLM 서버 오류 응답 {response.status_code}: {detail}")
    data = response.json()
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
        "seconds": seconds,
        "finish_reason": choice.get("finish_reason", ""),
    }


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


def stream_request(url, body, timeout=120):
    """스트리밍 요청 1건을 보내고 조각이 오는 시간을 잼(LLM 서버, 게이트웨이 어느 쪽에도 씀).

    입력
      url: 요청 주소 전체(예: "http://127.0.0.1:9570/v1/chat/completions")
      body: 요청 본문 dict("stream": True는 이 함수가 넣음)
      timeout: 조각 하나를 기다릴 최대 시간(초)
    반환: 결과 dict
      status: HTTP 상태 코드(200이 아니면 아래 값은 비어 있음)
      text: 받은 글자 조각을 이어 붙인 답
      ttft: 첫 글자 조각까지 걸린 시간(초, 글자가 하나도 없으면 None)
      total: 끝까지 걸린 시간(초)
      chunks: 글자가 실린 조각 수
      headers: 응답 헤더 dict(이름은 소문자, 예: headers["x-upstream"])
      error: 200이 아닐 때 응답 본문 앞부분
    """
    payload = dict(body)       # 받은 dict를 바꾸지 않게 사본을 만듦
    payload["stream"] = True
    start = time.perf_counter()
    response = requests.post(url, json=payload, stream=True, timeout=timeout)
    headers = {}
    for name in response.headers:   # 헤더 이름을 소문자로 맞춰 dict에 옮김
        headers[name.lower()] = response.headers[name]
    result = {"status": response.status_code, "text": "", "ttft": None, "total": None,
              "chunks": 0, "headers": headers, "error": ""}
    if response.status_code != 200:
        result["error"] = response.text[:300]
        result["total"] = time.perf_counter() - start
        response.close()
        return result
    pieces = []
    for raw_line in response.iter_lines():   # 서버가 보내는 줄을 오는 대로 하나씩 받음
        piece = stream_text(raw_line)
        if piece == "":
            continue
        if result["ttft"] is None:   # 첫 글자 조각이 온 시각
            result["ttft"] = time.perf_counter() - start
        pieces.append(piece)
    response.close()
    result["text"] = "".join(pieces)
    result["chunks"] = len(pieces)
    result["total"] = time.perf_counter() - start
    return result


def chat_stream(base_url, messages, max_tokens=256, temperature=0.0):
    """채팅 요청 1건을 스트리밍으로 보내고 TTFT와 전체 시간을 잼.

    입력: chat과 같음(base_url, messages, max_tokens, temperature)
    반환: stream_request와 같은 dict(status, text, ttft, total, chunks, headers, error)
    """
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": NO_THINK,   # 생각 출력 끔
    }
    url = server_root(base_url) + "/v1/chat/completions"
    return stream_request(url, body)


# ---------- 동시 실행(스레드) ----------
def thread_worker(function, items, results, shared):
    """스레드 하나가 하는 일: 남은 항목을 하나씩 가져가 function을 부르고 결과를 제자리에 적음.

    입력
      function, items: run_in_threads와 같음
      results: 결과를 적을 리스트(items와 같은 길이)
      shared: {"next": 다음 순번, "lock": 자물쇠, "error": 첫 오류}
    반환: 없음
    """
    while True:
        shared["lock"].acquire()   # 순번을 고르는 동안은 한 스레드만 들어옴
        index = shared["next"]
        shared["next"] = index + 1
        shared["lock"].release()
        if index >= len(items):   # 남은 항목 없음 → 이 스레드는 끝
            return
        if shared["error"] is not None:   # 다른 스레드에서 오류가 남 → 더 진행하지 않음
            return
        try:
            results[index] = function(items[index])
        except BaseException as error:   # 오류는 숨기지 않고 모아 두었다가 그대로 올림
            shared["error"] = error
            return


def run_in_threads(function, items, workers):
    """함수 하나를 항목마다 부르되, 스레드 여러 개로 동시에 실행.

    입력
      function: 항목 하나를 받아 결과를 돌려주는 함수 — function(item)으로 불림
      items: 항목 리스트
      workers: 동시에 실행할 수(스레드 수)
    반환: 결과 리스트(items와 같은 순서)
    - 스레드 workers개가 항목을 앞에서부터 하나씩 가져가고, 끝나면 바로 다음 것을 가져감
    - function 안에서 오류가 나면 그 오류를 그대로 올림(아직 채우지 않은 TODO도 그대로 보임)
    예: results = serving_utils.run_in_threads(ask_one, questions, 4)
    """
    results = []
    for item in items:   # 결과 칸을 항목 수만큼 미리 만듦
        results.append(None)
    shared = {"next": 0, "lock": threading.Lock(), "error": None}
    threads = []
    for number in range(min(workers, len(items))):
        thread = threading.Thread(target=thread_worker,
                                  args=(function, items, results, shared), daemon=True)
        thread.start()
        threads.append(thread)
    for thread in threads:   # 모든 스레드가 끝날 때까지 기다림
        thread.join()
    if shared["error"] is not None:
        raise shared["error"]
    return results


# ---------- 자가 점검 ----------
def self_check():
    """서버 켜기 → 채팅 1건 → 스트리밍 1건 → 끄기를 차례로 해 보고 값을 화면에 냄.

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
    stream = chat_stream(server["base_url"], messages, 32)
    print("스트리밍:", {"status": stream["status"], "text": stream["text"],
                    "ttft": stream["ttft"], "total": stream["total"], "chunks": stream["chunks"]})
    stop_server(server)
    assert answer["text"] != "", "채팅 답이 비어 있음"
    assert stream["status"] == 200, "스트리밍 응답이 200이 아님"
    assert stream["chunks"] > 0, "스트리밍 조각이 오지 않음"
    print("[PASS] serving_utils")


atexit.register(stop_all_servers)    # 프로그램이 끝날 때 남은 서버를 끔

# 이 파일을 직접 실행했을 때만 자가 점검을 함 (다른 파일에서 import하면 실행하지 않음)
if __name__ == "__main__":
    self_check()
