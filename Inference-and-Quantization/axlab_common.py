"""2회차 공용 헬퍼(week2_3 · ex00~ex03): llama.cpp 바이너리 위치, 모델 경로, llama-server 수명주기, VRAM 측정.

- 모든 실습 파일이 이 모듈만 import (학생용 _q.py도 동일)
- 바이너리 위치(Linux/RunPod): 환경변수 LLAMA_CPP_DIR > /workspace/llama.cpp/build/bin > /root/llama.cpp/build/bin > PATH
  · /root/llama.cpp: 볼륨에서 빌드·실행이 안 될 때(글로벌 볼륨) pod_setup_uv_linux.sh가 빌드하는 컨테이너 디스크 위치
- 모델 캐시: HF_HOME(RunPod: pod_setup_uv_linux.sh가 /root/hf로 지정 · README_LINUX.md) — 코드에 하드코딩하지 않음
"""

from __future__ import annotations

import contextlib
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE  # 주차 폴더(week2_3) — results/는 코드와 같은 폴더에 있음
RESULTS = ROOT / "results"
EXE = ""  # Linux: 실행 파일 확장자 없음
LLAMA_HOMES = [Path("/workspace/llama.cpp"), Path("/root/llama.cpp")]  # pod_setup 기본(볼륨) · 대체(컨테이너 디스크)

# 이 회차에서 쓰는 모델 (HF 기본 캐시 공유)
MODELS = {
    "qwen35_4b_q4km": ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf"),
    "qwen35_4b_q3km": ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q3_K_M.gguf"),
    "qwen35_2b_q8": ("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q8_0.gguf"),
    "qwen36_35b_a3b_iq3": ("unsloth/Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"),
}
HF_BASE = "Qwen/Qwen3.5-0.8B"  # ex02 샘플러 실습 원본(safetensors · transformers로 로드)


def llama_dir() -> Path:
    """llama-server 등 실행 파일 폴더 · 환경변수가 가리키는 곳에 없으면 기본 위치를 차례로 봄."""
    env = os.environ.get("LLAMA_CPP_DIR")
    if env and (Path(env) / f"llama-server{EXE}").exists():
        return Path(env)
    for home in LLAMA_HOMES:  # 볼륨 빌드 → 컨테이너 디스크 빌드 순
        if (home / "build" / "bin" / f"llama-server{EXE}").exists():
            return home / "build" / "bin"
    exe = shutil.which("llama-server")
    if exe:
        return Path(exe).parent
    if env:  # 어디에도 없음 → 지정한 경로 그대로(실패 메시지에 그 경로가 나옴)
        return Path(env)
    raise FileNotFoundError("llama.cpp 바이너리를 찾지 못함 — LLAMA_CPP_DIR 지정 필요")


def tool(name: str) -> str:
    return str(llama_dir() / f"{name}{EXE}")


def model_path(key: str) -> str:
    """HF 캐시에서 GGUF 경로 반환(없으면 다운로드)."""
    from huggingface_hub import hf_hub_download

    repo, fn = MODELS[key]
    return hf_hub_download(repo, fn)


def gpu_mem_used_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    return int(out.strip().splitlines()[0])


def port_in_use(port: int) -> bool:
    """127.0.0.1:port에 접속되면 True(0.0.0.0에 bind한 nginx 등도 잡힘)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


PORT_SPAN = 100  # 포트가 겹치면 port+1 ~ port+PORT_SPAN까지 차례로 봄


def free_port(port: int, span: int = PORT_SPAN) -> int:
    """port부터 1씩 올리며 비어 있는 첫 포트 반환 · port+span까지 모두 사용 중이면 실패."""
    for p in range(port, port + span + 1):
        if not port_in_use(p):
            if p != port:
                print(f"[안내] :{port} 사용 중 → 비어 있는 :{p}로 기동", flush=True)
            return p
    raise RuntimeError(f":{port}~:{port + span} 모두 사용 중 · llama-server 기동 중단 "
                       f"(확인: ss -ltnp | grep :{port})")


def is_llama_server(port: int) -> bool:
    """port의 /health가 llama-server 응답({"status": "ok"})이면 True (nginx 등 HTML 200은 False)."""
    try:
        r = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
        body = r.json()
    except (requests.RequestException, ValueError):
        return False
    return r.status_code == 200 and isinstance(body, dict) and body.get("status") == "ok"


def _log_tail(log_path: Path | None, n: int = 15) -> str:
    """로그 파일 마지막 n줄(없거나 못 읽으면 빈 문자열)."""
    if log_path is None:
        return ""
    try:
        lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-n:])


def wait_health(port: int, proc: subprocess.Popen | None = None,
                log_path: Path | None = None, timeout: float = 180) -> None:
    """/health가 llama-server 응답({"status": "ok"})일 때까지 기다림 · 띄운 프로세스(proc)가 먼저 죽으면 바로 실패.

    - proc 확인 이유: 같은 포트를 다른 프로세스(nginx 등)가 쓰면 bind 실패로 서버는 죽었는데
      그 프로세스의 200 응답을 받고 잘못 통과함 → 포트 충돌 · 모델 경로 오류 · OOM을 즉시 드러냄
    - 본문 확인 이유: 기동 직후 첫 요청은 proc이 죽기 전에 다른 서버의 200(HTML)을 받을 수 있음
    """
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            msg = f"llama-server 종료(rc={proc.returncode}) · 로그: {log_path or '(저장 안 함 · results/logs 폴더 없음)'}"
            tail = _log_tail(log_path)
            if tail:
                msg += "\n--- 로그 마지막 줄 ---\n" + tail
            raise RuntimeError(msg)
        try:
            r = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
            if r.status_code == 200:
                try:
                    body = r.json()
                except ValueError:  # HTML 등 → llama-server가 아닌 서버가 이 포트에서 응답
                    raise RuntimeError(f":{port}에서 llama-server가 아닌 서버가 응답함(포트 충돌) · "
                                       f"Content-Type: {r.headers.get('Content-Type')}") from None
                if isinstance(body, dict) and body.get("status") == "ok":
                    return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise TimeoutError(f"llama-server(:{port})가 {timeout}s 안에 준비되지 않음")


@contextlib.contextmanager
def llama_server(model: str, port: int = 8091, ctx: int = 4096, ngl: int = 99,
                 extra: list[str] | None = None, log_name: str = "llama-server.log"):
    """llama-server 기동 → (health 대기) → yield → 반드시 종료.

    - port가 사용 중이면 port+1 ~ port+PORT_SPAN 중 비어 있는 첫 포트로 기동(free_port)
      → 실제 포트는 yield 값의 port · base_url로 확인(호출 쪽은 base_url만 씀)
    yield 값: dict(base_url, port, vram_before, vram_after_load, proc, cmd)
    """
    port = free_port(port)  # 다른 프로세스가 쓰는 포트에 띄우면 bind 실패로 바로 죽음 → 빈 포트로 옮김
    RESULTS.mkdir(parents=True, exist_ok=True)
    before = gpu_mem_used_mib()
    cmd = [tool("llama-server"), "-m", model, "--port", str(port), "-c", str(ctx),
           "-ngl", str(ngl), "--jinja", "--no-webui",
           "-lv", "4"]  # 로그 수준 4: 기동 로그에 모델·KV·compute 버퍼 크기 줄이 나옴(기본 3에서는 안 나옴)
    if extra:  # 추가 옵션이 있으면 뒤에 붙임
        cmd = cmd + extra
    if (RESULTS / "logs").exists():  # 로그 폴더가 있으면 파일로 · 없으면 버림
        log_path = RESULTS / "logs" / log_name
        log = open(log_path, "w", encoding="utf-8")
    else:
        log_path = None
        log = open(os.devnull, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_health(port, proc, log_path)
        time.sleep(1.0)
        info = {"base_url": f"http://127.0.0.1:{port}", "port": port, "vram_before": before,
                "vram_after_load": gpu_mem_used_mib(), "proc": proc, "cmd": cmd}
        yield info
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def run(cmd: list[str], log_file: Path | None = None, timeout: int | None = None) -> str:
    """외부 바이너리 실행, stdout+stderr를 문자열로 반환(로그 파일에도 저장)."""
    argv = []
    for c in cmd:  # Path 등 인자를 모두 문자열로
        argv.append(str(c))
    print("$", " ".join(argv), flush=True)
    p = subprocess.run(argv, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    out = p.stdout + p.stderr
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(out, encoding="utf-8")
    if p.returncode != 0:
        print(out[-3000:], file=sys.stderr)
        raise RuntimeError(f"명령 실패(rc={p.returncode}): {cmd[0]}")
    return out


def ensure_dirs() -> None:
    for d in (RESULTS, RESULTS / "logs"):
        d.mkdir(parents=True, exist_ok=True)
