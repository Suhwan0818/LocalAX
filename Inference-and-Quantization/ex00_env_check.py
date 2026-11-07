"""ex00_env_check.py — 2회차 환경 점검 (week2_3 · ex01~ex03용)

- 대응 슬라이드: M3 'llama.cpp 실행 파일 6종' · '파일명으로 읽는 모델 스펙'
- 점검: Python·torch·CUDA·GPU·VRAM·bf16 · nvidia-smi · llama.cpp 도구 5개
        · HF 캐시 모델 3개(받지 않고 확인만) · HF 캐시 디스크 여유
- 판정: "fail"이 하나라도 있으면 PASS false · "warn"은 통과에 영향 없음 · 항목마다 대책을 함께 출력
- 실행: pyc ex00_env_check.py
- 기호: VRAM: GPU 메모리 · MiB: 2^20바이트 · GB: 10^9바이트 · sm_XX: GPU 아키텍처 번호(compute capability)
        · bf16: 16비트 부동소수 · GGUF: llama.cpp 모델 파일 · HF: Hugging Face
"""
from __future__ import annotations
import json, os, platform, shutil, subprocess, sys
from pathlib import Path

from huggingface_hub import constants, try_to_load_from_cache

import axlab_common as ax

HERE = Path(__file__).resolve().parent
VRAM_MIN_MIB = 20_000        # 24GB급(RTX 4090 · L4 · A5000 · 3090)
GPU_ARCHS = ["sm_86", "sm_89", "sm_90", "sm_120"]  # pod_setup의 llama.cpp CUDA 빌드 대상(CUDA_ARCHS)
GPU_BUSY_MIB = 1_000         # 점검 시작 때 이보다 많이 쓰고 있으면 남은 llama-server 등을 의심
LLAMA_TOOLS = ["llama-server", "llama-bench", "llama-quantize", "llama-perplexity", "llama-imatrix"]
REBUILD = "pod_setup_uv_linux.sh를 --no-llama 없이 다시 실행"
Q4, MOE = ax.MODELS["qwen35_4b_q4km"], ax.MODELS["qwen36_35b_a3b_iq3"]  # (저장소, GGUF 파일)
REQUIRED_MODELS = [  # (저장소, 확인할 파일, 받는 크기 GB) · tools_fetch.py가 받는 3개 · 크기는 HF 캐시 실측
    (Q4[0], [Q4[1]], 2.74),      # ex01 · ex01b · ex03
    (MOE[0], [MOE[1]], 13.21),   # ex03
    (ax.HF_BASE, ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json",
                  "model.safetensors-00001-of-00001.safetensors"], 1.77),  # ex02 (원본 전체 snapshot)
]

FAIL: list[str] = []   # 실패 항목(대책 포함) · 하나라도 있으면 PASS false
WARN: list[str] = []   # 경고(대책 포함) · 통과 여부에는 영향 없음


def check_nvidia_smi() -> dict:
    """nvidia-smi: 드라이버 · 사용 중 VRAM (ex01 · ex03의 VRAM 측정이 이 명령을 씀)"""
    cmd = ["nvidia-smi", "--query-gpu=driver_version,memory.used", "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True).stdout
        driver, used = out.strip().splitlines()[0].split(",")   # 첫 GPU 줄 → 쉼표로 나눈 2칸
        r = {"driver": driver.strip(), "vram_used_mib": int(used)}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:  # 명령 없음 · 실패 · 형식 다름
        FAIL.append(f"nvidia-smi 실행 실패({type(e).__name__}) → ex01 · ex03의 VRAM 측정 불가 · GPU Pod인지 확인")
        return {"ok": False}
    if r["vram_used_mib"] > GPU_BUSY_MIB:   # 실습 전인데 GPU 메모리를 쓰는 프로세스가 있음
        WARN.append(f"GPU 메모리 {r['vram_used_mib']:,} MiB 사용 중 → VRAM 측정값이 커짐 · "
                    "남은 llama-server는 pkill -f llama-server로 종료")
    return r


def check_torch() -> dict:
    """Python · torch · CUDA · GPU 이름 · VRAM · capability · bf16 행렬곱"""
    r = {"python": platform.python_version(), "executable": sys.executable, "os": platform.platform()}
    if sys.version_info[:2] not in [(3, 11), (3, 12)]:   # pyproject: >=3.11,<3.13
        WARN.append(f"Python {r['python']} → pyproject 기준 3.11~3.12 · pyc(venv의 python)로 실행했는지 확인")
    try:
        import torch
    except Exception as e:   # 패키지 없음 · 라이브러리 로드 실패
        FAIL.append(f"torch 임포트 실패({type(e).__name__}) → pod_setup_uv_linux.sh 다시 실행")
        return r
    r["torch"] = torch.__version__
    r["cuda_available"] = torch.cuda.is_available() and torch.cuda.device_count() > 0
    if not r["cuda_available"]:   # GPU 없는 Pod · 드라이버 문제 → GPU 항목은 건너뜀
        FAIL.append("CUDA 사용 불가 → GPU Pod인지 · nvidia-smi 출력 확인")
        return r
    try:
        p = torch.cuda.get_device_properties(0)
    except Exception as e:   # CUDA 초기화 오류 등
        FAIL.append(f"GPU 정보 읽기 실패({type(e).__name__}) → GPU · 드라이버 확인")
        return r
    r["gpu"] = p.name
    r["vram_mib"] = p.total_memory // 2**20
    r["capability"] = f"sm_{p.major}{p.minor}"
    if r["vram_mib"] <= VRAM_MIN_MIB:
        FAIL.append(f"VRAM {r['vram_mib']:,} MiB ≤ {VRAM_MIN_MIB:,} MiB → 24GB급 GPU 필요(RTX 4090 · L4 · A5000 · 3090)")
    if r["capability"] not in GPU_ARCHS:
        WARN.append(f"검증하지 않은 GPU 아키텍처 {r['capability']} → llama.cpp 빌드 대상 sm_86/89/90/120 밖이면 GPU 실행 실패 가능")
    try:
        x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
        r["bf16_matmul_ok"] = bool(torch.isfinite(x @ x).all().item())
    except Exception as e:   # 이 GPU용 커널 없음 등
        r["bf16_matmul_ok"] = False
        r["bf16_error"] = f"{type(e).__name__}: {str(e).strip()[:200]}"
    if not r["bf16_matmul_ok"]:
        FAIL.append("bf16 행렬곱 실패 → ex02(bf16 모델) 실행 불가 · GPU · 드라이버 확인")
    return r


def llama_version() -> str:
    """llama-server --version의 version 줄 (실행이 안 되면 실패로 기록)"""
    try:
        p = subprocess.run([ax.tool("llama-server"), "--version"], capture_output=True, text=True,
                           errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        FAIL.append(f"llama-server 실행 실패({type(e).__name__}) → {REBUILD}")
        return ""
    ver = ""
    for ln in (p.stdout + p.stderr).splitlines():   # 앞에 CUDA 장치 줄이 올 수 있어 version 줄을 찾음
        if ln.startswith("version"):
            ver = ln.strip()
            break
    if p.returncode != 0 or not ver:
        FAIL.append(f"llama-server --version 실패(rc={p.returncode}) → {REBUILD}")
    return ver


def check_llama() -> dict:
    """llama.cpp 도구 5개 · llama-server --version"""
    r = {}
    try:
        r["llama_dir"] = str(ax.llama_dir())   # LLAMA_CPP_DIR > /workspace/llama.cpp/build/bin > /root/llama.cpp/build/bin > PATH
    except FileNotFoundError:
        r["llama_dir"] = None
        FAIL.append(f"llama.cpp 도구 폴더 없음 → {REBUILD}(처음 한 번 빌드 · 수 분 이상)")
    if r["llama_dir"]:
        tools = {}
        missing = []
        for t in LLAMA_TOOLS:   # 실행 파일 이름 = 도구 이름(Linux는 확장자 없음)
            tools[t] = os.path.exists(ax.tool(t))
            if not tools[t]:
                missing.append(t)
        r["tools"] = tools
        if missing:
            FAIL.append(f"llama.cpp 도구 없음: {', '.join(missing)} ({r['llama_dir']}) → {REBUILD}")
        if tools["llama-server"]:
            r["version"] = llama_version()
    return r


def check_models() -> tuple:
    """HF 캐시의 필수 모델 3개를 파일 단위로 확인(받지 않음) → (결과, 더 받아야 할 GB)"""
    cache = constants.HF_HUB_CACHE   # HF_HUB_CACHE > HF_HOME/hub (RunPod: /root/hf/hub)
    if cache.startswith("/workspace"):   # 글로벌 볼륨은 파일 잠금·rename 미지원
        WARN.append(f"HF 캐시가 글로벌 볼륨({cache}) → 받기 실패 가능 · source ~/.bashrc 후 echo $HF_HOME이 /root/hf인지 확인")
    found = {}
    need_gb = 0.0
    for repo, files, gb in REQUIRED_MODELS:
        missing = []
        for f in files:   # 캐시에 있으면 경로 문자열 · 없으면 None 등
            if not isinstance(try_to_load_from_cache(repo, f), str):
                missing.append(f)
        found[repo] = len(missing) == 0
        if missing:   # 하나라도 없으면 실패
            need_gb += gb
            FAIL.append(f"HF 캐시에 없음: {repo} ({', '.join(missing)}) → pyc tools_fetch.py")
    return {"hf_cache": cache, "hf_models": found}, need_gb


def existing_dir(path: Path) -> Path:
    """path가 아직 없으면 있는 상위 폴더 (예: 처음 받기 전의 HF 캐시)"""
    p = path
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def free_space(path: Path) -> tuple:
    """path가 있는 디스크의 (여유 GB, 장치 번호) · 아직 없는 폴더면 있는 상위 폴더 기준"""
    p = existing_dir(path)   # 예: 처음 받기 전의 HF 캐시 폴더
    return round(shutil.disk_usage(p).free / 1e9, 1), os.stat(p).st_dev


def check_disk(model_gb: float) -> dict:
    """디스크 여유: HF 캐시(받을 모델) → 모자라면 경고와 대책"""
    hf_free, _ = free_space(Path(constants.HF_HUB_CACHE))
    r = {"hf_cache": {"path": constants.HF_HUB_CACHE, "free_gb": hf_free, "need_gb": round(model_gb, 1)}}
    if hf_free < model_gb:
        WARN.append(f"HF 캐시 디스크 여유 {hf_free} GB < 받을 모델 {model_gb:.1f} GB → 컨테이너 디스크 확장(강사에게 알림) · "
                    "안 쓰는 모델은 hf cache rm으로 삭제")
    return r


# ---------- wrapper 이름표 ----------
# 실제 동작: setup_ 준비 · run_ 실행 · save_ 저장
# 디버깅·로그·시각화: debug_ 검증 · log_ 화면 출력 · viz_ 그래프
def main() -> None:
    res = run_env_check()
    log_report(res)
    debug_exit_code(res)


def run_env_check() -> dict:
    """환경 점검 → 항목별 결과 · 경고 · 실패 · 통과 여부"""
    smi = check_nvidia_smi()   # torch가 GPU 메모리를 잡기 전에 사용 중 VRAM부터 확인
    res = check_torch()
    res["nvidia_smi"] = smi
    res["llama"] = check_llama()
    res["models"], model_gb = check_models()
    res["disk"] = check_disk(model_gb)
    res["warn"] = WARN
    res["fail"] = FAIL
    res["PASS"] = len(FAIL) == 0   # 실패 항목이 없으면 통과
    return res


def log_report(res) -> None:
    """점검 결과를 json 형식으로 출력 (마지막 부분 "PASS")"""
    print(json.dumps(res, ensure_ascii=False, indent=2))


def debug_exit_code(res) -> None:
    """통과면 0 · 실패면 1로 종료"""
    exit_code = 1
    if res["PASS"]:   # 통과면 0 (셸에서 성공)
        exit_code = 0
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
