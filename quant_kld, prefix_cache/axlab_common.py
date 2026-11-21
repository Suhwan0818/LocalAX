"""M4 양자화 실습(ex05) 도우미: llama.cpp 도구 위치, 명령 실행, llama-server 켜기/끄기, VRAM, 표(CSV)

- 실습 파일은 이 모듈을 ax라는 이름으로 불러 씀: import axlab_common as ax
- 실행 파일 위치(Linux/RunPod): 환경 변수 LLAMA_CPP_DIR > /workspace/llama.cpp/build/bin
  > /root/llama.cpp/build/bin > PATH
  - /root/llama.cpp: 볼륨에서 빌드와 실행이 안 될 때 쓰는 컨테이너 디스크 위치
- 소스(convert_hf_to_gguf.py): 환경 변수 LLAMA_CPP_SRC > /workspace/llama.cpp > /root/llama.cpp
- GGUF 생성물(ex05): 환경 변수 AXLAB_WORK > /root/work(Linux) > 이 폴더의 work/(Windows 등)
  - /root/work: 컨테이너 디스크, 모델 캐시(/root/hf)와 같은 디스크, 볼륨은 파일 되돌아쓰기를 못 할 수 있음
- 모델 캐시: 환경 변수 HF_HOME(RunPod: /root/hf) — 코드에 적어 두지 않음
- 약속
  - 경로는 모두 문자열
  - 값을 여러 개 돌려줄 때는 dict 하나
  - 서버는 start_ / stop_ 한 쌍

기호
  GGUF: llama.cpp 모델 파일 형식
  VRAM: GPU 메모리
  MiB: 2^20바이트
  CSV: 쉼표로 칸을 나눈 표 파일
  NaN: 값이 없다는 표시(Not a Number)
  PATH: 실행 파일을 찾는 폴더 목록
  rc: 종료 코드(0이면 성공)
  /health: llama-server의 준비 상태 확인 주소
  ctx: 컨텍스트 길이(토큰)
  ngl: GPU에 올릴 층 수
"""

import atexit
import csv
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time

import requests

HERE = os.path.dirname(os.path.realpath(__file__))   # 이 파일이 있는 폴더(week4)
ROOT = HERE                                          # 주차 폴더 — results/는 코드와 같은 폴더에 둠
RESULTS = os.path.join(ROOT, "results")              # 결과 폴더(csv, png)
LOGS = os.path.join(RESULTS, "logs")                 # 로그 폴더(변환, imatrix, KLD, 서버 기동 로그)
DATA = os.path.join(HERE, "data")                    # 실습 데이터(보정 텍스트, 평가 텍스트)
WORK = os.path.join(HERE, "work")                    # GGUF 생성물(다시 만들 수 있음), Windows 등의 기본
if os.name == "posix" and os.access("/root", os.W_OK):   # RunPod(Linux): 컨테이너 디스크에 만듦
    WORK = "/root/work"
if os.environ.get("AXLAB_WORK"):                     # 환경 변수 AXLAB_WORK가 있으면 그 폴더를 씀
    WORK = os.path.normpath(os.environ["AXLAB_WORK"])
EXE = ""                                             # Linux: 실행 파일 확장자 없음
LLAMA_HOMES = ["/workspace/llama.cpp", "/root/llama.cpp"]   # 기본(볼륨), 대체(컨테이너 디스크)
HF_BASE = "Qwen/Qwen3.5-0.8B"                        # 양자화 실습 원본(safetensors)
PORT_SPAN = 50                                       # 포트가 겹치면 port+1 ~ port+PORT_SPAN을 차례로 봄
RUNNING_SERVERS = []                                 # 켜 둔 llama-server 목록 → 프로그램이 끝날 때 끔


# ---------- llama.cpp 위치 ----------
def llama_dir():
    """llama-server 등 실행 파일이 있는 폴더를 찾음.

    입력: 없음
    반환: 폴더 경로(문자열)
    - 찾는 순서: 환경 변수 LLAMA_CPP_DIR → /workspace/llama.cpp/build/bin
      → /root/llama.cpp/build/bin → PATH
    """
    env = os.environ.get("LLAMA_CPP_DIR")
    if env and os.path.exists(os.path.join(env, "llama-server" + EXE)):
        return os.path.normpath(env)
    for home in LLAMA_HOMES:   # 볼륨 빌드 → 컨테이너 디스크 빌드 순
        bin_dir = os.path.join(home, "build", "bin")
        if os.path.exists(os.path.join(bin_dir, "llama-server" + EXE)):
            return bin_dir
    found = shutil.which("llama-server")
    if found:
        return os.path.dirname(found)
    if env:   # 어디에도 없음 → 지정한 경로 그대로(실패 메시지에 그 경로가 나옴)
        return os.path.normpath(env)
    raise FileNotFoundError("llama.cpp 바이너리를 찾지 못함 — LLAMA_CPP_DIR 지정 필요")


def llama_src():
    """convert_hf_to_gguf.py가 있는 llama.cpp 소스 폴더를 찾음.

    입력: 없음
    반환: 폴더 경로(문자열)
    - 찾는 순서: 환경 변수 LLAMA_CPP_SRC → /workspace/llama.cpp → /root/llama.cpp
    """
    env = os.environ.get("LLAMA_CPP_SRC")
    if env and os.path.exists(os.path.join(env, "convert_hf_to_gguf.py")):
        return os.path.normpath(env)
    for home in LLAMA_HOMES:   # 볼륨 → 컨테이너 디스크 순
        if os.path.exists(os.path.join(home, "convert_hf_to_gguf.py")):
            return home
    if env:   # 어디에도 없음 → 지정한 경로 그대로
        return os.path.normpath(env)
    raise FileNotFoundError("llama.cpp 소스를 찾지 못함 — LLAMA_CPP_SRC 지정 필요")


def tool(name):
    """llama.cpp 실행 파일의 전체 경로.

    입력: name: 실행 파일 이름(예: "llama-quantize")
    반환: 경로(문자열)
    """
    return os.path.join(llama_dir(), name + EXE)


# ---------- 명령 실행 ----------
def run(command, log_file=None, timeout=None):
    """바깥 프로그램을 실행하고 그 프로그램이 화면에 낸 글을 문자열로 받음.

    입력
      command: 명령 리스트(프로그램 경로 + 옵션들)
      log_file: 출력을 저장할 파일 경로(없으면 None)
      timeout: 기다릴 최대 시간(초, None이면 끝날 때까지)
    반환
      출력 문자열(stdout + stderr)
      실패(rc ≠ 0)하면 출력 끝부분을 보여 주고 RuntimeError
    """
    argv = []
    for part in command:   # 숫자 등 인자를 모두 문자열로
        argv.append(str(part))
    print("$", " ".join(argv), flush=True)   # 실행하는 명령을 화면에 그대로 보여 줌
    result = subprocess.run(argv, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout)
    output = result.stdout + result.stderr
    if log_file:
        folder = os.path.dirname(log_file)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(output)
    if result.returncode != 0:
        print(output[-3000:], file=sys.stderr)   # 출력의 마지막 3,000자
        raise RuntimeError(f"명령 실패(rc={result.returncode}): {command[0]}")
    return output


def read_json_list(output):
    """프로그램 출력 글에서 JSON 목록([ … ]) 부분만 꺼내 파이썬 리스트로 바꿈.

    입력: output: 출력 문자열(JSON 앞뒤에 다른 글이 섞여 있어도 됨)
    반환
      리스트(JSON 목록의 내용)
      [ ] 쌍이 없으면 ValueError
    """
    start = output.find("[")    # 첫 '['의 자리
    end = output.rfind("]")     # 마지막 ']'의 자리
    if start == -1 or end == -1:
        raise ValueError("출력에 JSON 목록([ … ])이 없음")
    return json.loads(output[start:end + 1])


def ensure_dirs():
    """결과(results), 로그(results/logs), 생성물(work) 폴더를 만듦(이미 있으면 그대로).

    입력: 없음
    반환: 없음
    """
    for folder in [RESULTS, LOGS, WORK]:
        os.makedirs(folder, exist_ok=True)


# ---------- GPU와 포트 ----------
def gpu_mem_used_mib():
    """지금 GPU 메모리(VRAM) 사용량을 nvidia-smi로 읽음.

    입력: 없음
    반환: 사용량(MiB, 정수, GPU가 여러 개면 첫 번째 GPU)
    """
    command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    text = result.stdout.strip()
    lines = text.split("\n")
    return int(lines[0])


def port_in_use(port):
    """포트를 이미 다른 프로그램이 쓰고 있는지 확인.

    입력: port: 포트 번호
    반환: True(127.0.0.1:port에 접속됨, 0.0.0.0에 연 nginx 등도 잡힘) / False
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.5)
    code = sock.connect_ex(("127.0.0.1", port))   # 0이면 접속 성공 = 누군가 쓰는 중
    sock.close()
    return code == 0


def free_port(port, span=PORT_SPAN):
    """port부터 1씩 올리며 비어 있는 첫 포트를 찾음.

    입력
      port: 원하는 포트
      span: 더 살펴볼 범위(port+span까지)
    반환
      비어 있는 포트 번호
      모두 사용 중이면 RuntimeError
    """
    for candidate in range(port, port + span + 1):
        if not port_in_use(candidate):
            if candidate != port:
                print(f"[안내] :{port} 사용 중 → 비어 있는 :{candidate}로 기동", flush=True)
            return candidate
    last = port + span
    raise RuntimeError(f":{port}~:{last} 모두 사용 중, llama-server 기동 중단 "
                       f"(확인: ss -ltnp | grep :{port})")


def is_llama_server(port):
    """그 포트에서 llama-server가 응답하는지 확인(이미 떠 있는 서버를 다시 쓸지 정할 때).

    입력: port: 포트 번호
    반환: True(/health 응답이 {"status": "ok"}) / False(응답 없음, nginx 등 다른 서버)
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


# ---------- llama-server 켜기와 끄기 ----------
def log_tail(log_path, count=15):
    """로그 파일의 마지막 몇 줄.

    입력
      log_path: 로그 파일 경로(없으면 None)
      count: 줄 수
    반환: 마지막 count줄을 이은 문자열(파일이 없거나 못 읽으면 빈 문자열)
    """
    if log_path is None:
        return ""
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return ""
    lines = text.split("\n")
    if len(lines) > 0 and lines[-1] == "":   # 파일 끝의 빈 줄 하나는 뺌
        lines = lines[:-1]
    return "\n".join(lines[-count:])


def wait_health(port, process=None, log_path=None, timeout=180):
    """llama-server가 준비될 때까지 기다림(/health 응답이 {"status": "ok"}가 될 때까지).

    입력
      port: 포트
      process: 띄운 서버 프로세스(없으면 None)
      log_path: 로그 파일 경로(없으면 None)
      timeout: 기다릴 최대 시간(초)
    반환: 없음(준비되면 돌아옴)
    - 띄운 프로세스가 먼저 죽으면 바로 RuntimeError: 포트 충돌, 모델 경로 오류, 메모리 부족을 즉시 드러냄
    - 응답 본문까지 확인: 같은 포트의 다른 서버(nginx 등)가 주는 200 응답에 속지 않음
    - timeout초 안에 준비되지 않으면 TimeoutError
    """
    started = time.time()
    while time.time() - started < timeout:
        if process is not None and process.poll() is not None:   # 서버 프로세스가 이미 끝남
            shown_path = log_path
            if shown_path is None:
                shown_path = "(저장 안 함, results/logs 폴더 없음)"
            message = f"llama-server 종료(rc={process.returncode}), 로그: {shown_path}"
            tail = log_tail(log_path)
            if tail:
                message = message + "\n--- 로그 마지막 줄 ---\n" + tail
            raise RuntimeError(message)
        try:
            response = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
        except requests.RequestException:   # 아직 포트를 열지 않음 → 1초 뒤 다시
            time.sleep(1)
            continue
        if response.status_code == 200:
            try:
                body = response.json()
            except ValueError:   # HTML 등 → llama-server가 아닌 서버가 이 포트에서 응답
                content_type = response.headers.get("Content-Type")
                raise RuntimeError(f":{port}에서 llama-server가 아닌 서버가 응답함(포트 충돌), "
                                   f"Content-Type: {content_type}") from None
            if isinstance(body, dict) and body.get("status") == "ok":
                return
        time.sleep(1)
    raise TimeoutError(f"llama-server(:{port})가 {timeout}s 안에 준비되지 않음")


def start_llama_server(model, port=9550, ctx=4096, ngl=99, extra=None,
                       log_name="llama-server.log"):
    """llama-server를 켜고 준비될 때까지 기다림, 켜기 전후의 VRAM 사용량도 잼.

    입력
      model: GGUF 파일 경로
      port: 원하는 포트
      ctx: 컨텍스트 길이(토큰)
      ngl: GPU에 올릴 층 수
      extra: 추가 옵션 리스트(없으면 None)
      log_name: results/logs에 남길 로그 파일 이름
    반환: 서버 정보 dict
      base_url: 요청 주소(예: http://127.0.0.1:9550)
      port: 실제로 쓴 포트
      vram_before: 켜기 전 VRAM 사용량(MiB)
      vram_after_load: 모델을 올린 뒤 사용량(MiB)
      process: 서버 프로세스
      command: 실행한 명령 리스트
      log_path: 로그 파일 경로(로그 폴더가 없으면 None)
      log_file: 열어 둔 로그 파일
    - port가 사용 중이면 port+1 ~ port+PORT_SPAN 중 비어 있는 첫 포트로 켬
      → 요청은 반환값의 base_url로 보냄
    - 다 쓰면 stop_llama_server(반환값)로 끔
    - 중간에 멈춰도 프로그램이 끝날 때 자동으로 끔(atexit)
    """
    port = free_port(port)   # 다른 프로그램이 쓰는 포트에 띄우면 바로 죽음 → 빈 포트로 옮김
    os.makedirs(RESULTS, exist_ok=True)
    vram_before = gpu_mem_used_mib()
    command = [tool("llama-server"), "-m", str(model), "--port", str(port), "-c", str(ctx),
               "-ngl", str(ngl), "--jinja", "--no-webui",
               "-lv", "4"]   # 로그 수준 4: 기동 로그에 모델, KV, compute 버퍼 크기 줄이 나옴
    if extra:   # 추가 옵션이 있으면 뒤에 붙임
        for option in extra:
            command.append(str(option))
    # 로그 폴더가 있으면 파일로
    # 없으면 버림
    if os.path.exists(LOGS):
        log_path = os.path.join(LOGS, log_name)
        log_file = open(log_path, "w", encoding="utf-8")
    else:
        log_path = None
        log_file = open(os.devnull, "w")
    process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
    server = {
        "base_url": f"http://127.0.0.1:{port}",
        "port": port,
        "vram_before": vram_before,
        "vram_after_load": None,
        "process": process,
        "command": command,
        "log_path": log_path,
        "log_file": log_file,
    }
    RUNNING_SERVERS.append(server)   # 끝날 때 자동으로 끌 목록에 올림
    try:
        wait_health(port, process, log_path)
        time.sleep(1.0)   # 메모리 사용량이 자리 잡도록 1초 기다림
        server["vram_after_load"] = gpu_mem_used_mib()
    except BaseException:   # 준비에 실패하거나 중간에 멈추면 서버를 끄고 오류를 그대로 올림
        stop_llama_server(server)
        raise
    return server


def stop_llama_server(server):
    """start_llama_server로 켠 서버를 끔(이미 꺼져 있으면 아무 일도 하지 않음).

    입력: server: start_llama_server의 반환값(dict)
    반환: 없음
    """
    process = server["process"]
    if process.poll() is None:   # 아직 실행 중
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:   # 30초 안에 안 끝나면 강제 종료
            process.kill()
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
    servers = []
    for server in RUNNING_SERVERS:
        servers.append(server)
    for server in servers:
        stop_llama_server(server)


atexit.register(stop_all_servers)   # 오류나 Ctrl+C로 중간에 멈춰도 서버가 남지 않게 함


# ---------- 표: 행 dict의 리스트 ↔ CSV, 화면 출력 ----------
def is_missing(value):
    """값이 없는 칸인지 확인.

    입력: value: 칸의 값
    반환: True(None 또는 NaN) / False
    """
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


def save_csv(rows, columns, path):
    """표(행 dict의 리스트)를 CSV 파일로 저장.

    입력
      rows: 행 dict의 리스트
      columns: 열 이름 리스트(저장할 순서)
      path: 파일 경로
    반환: 없음
    - 첫 줄은 열 이름
    - 값이 없는 칸(None, NaN, 키 없음)은 빈칸
    - 인코딩 utf-8-sig: 엑셀에서 열어도 한글이 깨지지 않음
    """
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator=os.linesep)   # 줄 끝은 운영체제 기본값
        writer.writerow(columns)
        for row in rows:
            cells = []
            for name in columns:
                value = None
                if name in row:
                    value = row[name]
                if is_missing(value):
                    cells.append("")
                else:
                    cells.append(value)
            writer.writerow(cells)


def column_values(texts):
    """CSV 한 열의 글자 칸들을 값으로 바꿈(load_csv가 씀).

    입력: texts: 그 열의 칸 문자열 리스트
    반환: 값 리스트
      모두 정수면 int
      모두 숫자면 float(빈칸은 NaN)
      아니면 문자열(빈칸은 NaN)
    """
    try:   # ① 모든 칸이 정수인가
        values = []
        for text in texts:
            values.append(int(text))
        return values
    except ValueError:
        pass
    try:   # ② 모든 칸이 숫자(또는 빈칸)인가
        values = []
        for text in texts:
            if text == "":
                values.append(math.nan)
            else:
                values.append(float(text))
        return values
    except ValueError:
        pass
    values = []   # ③ 그 밖에는 문자열 그대로
    for text in texts:
        if text == "":
            values.append(math.nan)
        else:
            values.append(text)
    return values


def load_csv(path):
    """CSV 파일을 표(행 dict의 리스트)로 읽음.

    입력: path: 파일 경로(첫 줄은 열 이름)
    반환: 행 dict의 리스트
      숫자 열은 숫자로
      빈칸은 NaN
    """
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        records = []
        for record in csv.reader(f):
            records.append(record)
    header = records[0]
    body = records[1:]
    columns = {}
    for column_index in range(len(header)):   # 열마다 자료형을 정해 값으로 바꿈
        texts = []
        for record in body:
            texts.append(record[column_index])
        columns[header[column_index]] = column_values(texts)
    rows = []
    for row_index in range(len(body)):
        row = {}
        for name in header:
            row[name] = columns[name][row_index]
        rows.append(row)
    return rows


def column_texts(values):
    """표 한 열의 값들을 화면에 보일 글자로 바꿈(table_text가 씀).

    입력: values: 그 열의 값 리스트
    반환: 두 값을 담은 dict
      texts = 글자 리스트
      numeric = 숫자 열이면 True
    - 소수 열: 소수 여섯째 자리까지 만든 뒤 모든 칸에 공통인 끝자리 0을 지움 → 열 안의 자릿수가 같아짐
    - 값이 없는 칸은 NaN
    """
    numeric = True
    has_float = False
    for value in values:
        if is_missing(value):
            has_float = True   # 빈칸이 섞인 숫자 열은 소수 열로 봄
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            numeric = False
        elif isinstance(value, float):
            has_float = True
    texts = []
    if not numeric or not has_float:   # 문자열 열, 정수 열: 값 그대로
        for value in values:
            if is_missing(value):
                texts.append("NaN")
            else:
                texts.append(str(value))
        return {"texts": texts, "numeric": numeric}
    for value in values:
        if is_missing(value):
            texts.append("NaN")
        else:
            texts.append(f"{value:.6f}")
    while True:   # 숫자 칸이 모두 0으로 끝나는 동안 끝자리 0을 하나씩 지움
        all_zero = False
        for text in texts:
            if text != "NaN":
                all_zero = True
        for text in texts:
            if text != "NaN" and not text.endswith("0"):
                all_zero = False
        if not all_zero:
            break
        for i in range(len(texts)):
            if texts[i] != "NaN":
                texts[i] = texts[i][:-1]
    for i in range(len(texts)):   # "16."처럼 소수점으로 끝나면 0 하나를 되돌림
        if texts[i].endswith("."):
            texts[i] = texts[i] + "0"
    return {"texts": texts, "numeric": numeric}


def table_text(rows, columns):
    """표(행 dict의 리스트)를 열을 맞춘 글로 만듦(화면 출력용).

    입력
      rows: 행 dict의 리스트
      columns: 보여 줄 열 이름 리스트(순서대로)
    반환: 여러 줄 문자열
      첫 줄은 열 이름
      값은 오른쪽 맞춤
      값이 없는 칸은 NaN
    """
    text_columns = []
    for name in columns:
        values = []
        for row in rows:
            if name in row:
                values.append(row[name])
            else:
                values.append(None)
        info = column_texts(values)
        header = name
        if info["numeric"]:   # 숫자 열은 이름 앞에 한 칸을 둠
            header = " " + name
        width = len(header)
        for text in info["texts"]:
            if len(text) > width:
                width = len(text)
        cells = [header.rjust(width)]
        for text in info["texts"]:
            cells.append(text.rjust(width))
        text_columns.append(cells)
    lines = []
    for line_index in range(len(rows) + 1):   # 열 이름 줄 + 행마다 한 줄
        parts = []
        for cells in text_columns:
            parts.append(cells[line_index])
        lines.append(" ".join(parts))
    return "\n".join(lines)
