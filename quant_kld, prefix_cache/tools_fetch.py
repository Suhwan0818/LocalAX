"""tools_fetch.py — 수업 4 실습 모델 사전 다운로드 (M4 양자화, M5 서빙 엔진)

- 대응: README_LINUX.md 2절 '모델 사전 다운로드'
    - 채울 코드 없음
    - 실행만
- 하는 일: 실습 모델 4개를 HF 캐시에 받고 받은 위치, 크기를 출력
    - 이미 받은 파일은 다시 받지 않음
    - Pod를 끄면 /root(컨테이너 디스크)가 사라짐 → Pod를 켤 때마다 실행
- 받는 모델 (합 15.5GB)
    Qwen/Qwen3.5-0.8B                            1.77GB  저장소 전체  M4 ex05_quant_kld (양자화 원본)
    Qwen/Qwen3-8B-GGUF, Qwen3-8B-Q4_K_M.gguf     5.03GB  파일 1개    M5 ex02, ex03, ex06_prefix_cache
    Qwen/Qwen3-0.6B-GGUF, Qwen3-0.6B-Q8_0.gguf   0.64GB  파일 1개    M5 ex03 (초안 모델)
    Qwen/Qwen3-4B-Instruct-2507                  8.06GB  저장소 전체  M5 ex01, ex02 (vLLM 서버)
- 옵션
    --dry-run    받지 않고 목록, 크기, 캐시에 있는지만 출력
    --skip-vllm  vLLM용 모델(8.06GB)은 받지 않음
                 vLLM 없이 되는 실습만 할 때
- 디스크 여유가 모자란 모델은 건너뛰고 나머지를 받음
- 받지 못한 모델과 조치는 마지막에 출력

- 기호
    HF: Hugging Face(모델 저장소 사이트)
    HF 캐시: 받은 모델을 보관해 두고 다시 쓰는 폴더
    HF_HOME: HF 캐시 위치를 정하는 환경 변수(RunPod: /root/hf)
    저장소: HF에서 모델 하나를 담은 묶음
    GGUF: llama.cpp 모델 파일 형식
    Q4_K_M, Q8_0: 4bit, 8bit 양자화 타입
    GB: 10^9바이트
    vLLM: GPU 서빙 엔진
    Pod: RunPod의 개인 GPU 서버
    컨테이너 디스크: Pod를 끄면 지워지는 디스크
실행: pyc tools_fetch.py
      pyc tools_fetch.py --dry-run
      pyc tools_fetch.py --skip-vllm
산출: 화면 출력
      모델 파일은 HF 캐시(RunPod: /root/hf/hub)에 저장
"""

import argparse
import os
import shutil
import sys

# 모델 캐시는 컨테이너 디스크(/root/hf)에 둠: 받는 곳(tools_fetch)과 읽는 곳(실습)이 같은 폴더를 보게 함
# HF_HOME이 없거나 볼륨(/workspace) 아래면 /root/hf로 바꿈 (huggingface_hub를 불러오기 전에 정해야 함)
if os.name == "posix" and os.access("/root", os.W_OK):   # RunPod(root 계정)일 때만
    home_on_volume = os.environ.get("HF_HOME", "/workspace").startswith("/workspace")   # 없을 때도 바꿈
    hub_on_volume = os.environ.get("HF_HUB_CACHE", "").startswith("/workspace")
    if home_on_volume or hub_on_volume:
        os.environ["HF_HOME"] = os.environ.get("AXLAB_HF_HOME", "/root/hf")
        os.environ["HF_HUB_CACHE"] = os.path.join(os.environ["HF_HOME"], "hub")

from huggingface_hub import constants
from huggingface_hub import hf_hub_download
from huggingface_hub import snapshot_download
from huggingface_hub import try_to_load_from_cache

MARGIN_GB = 1.0   # 모델 크기에 더해 남겨 둘 디스크 여유(GB)
# 받을 모델 목록
# ex00_env_check.py의 MODELS와 같은 내용 → 고치면 두 파일 모두 고칠 것
#   repo: HF 저장소 이름
#   file: 받을 파일 이름(""이면 저장소 전체)
#   gb: 받는 크기(GB)
#   use: 쓰는 실습
#   vllm: vLLM 서버만 쓰는 모델이면 True
#   check: 캐시에 있는지 확인할 파일들
MODELS = [
    {
        "repo": "Qwen/Qwen3.5-0.8B",
        "file": "",
        "gb": 1.77,
        "use": "M4 ex05_quant_kld (양자화 원본)",
        "vllm": False,
        "check": ["config.json", "tokenizer.json", "tokenizer_config.json",
                  "model.safetensors.index.json",
                  "model.safetensors-00001-of-00001.safetensors"],
    },
    {
        "repo": "Qwen/Qwen3-8B-GGUF",
        "file": "Qwen3-8B-Q4_K_M.gguf",
        "gb": 5.03,
        "use": "M5 ex02, ex03, ex06_prefix_cache",
        "vllm": False,
        "check": ["Qwen3-8B-Q4_K_M.gguf"],
    },
    {
        "repo": "Qwen/Qwen3-0.6B-GGUF",
        "file": "Qwen3-0.6B-Q8_0.gguf",
        "gb": 0.64,
        "use": "M5 ex03 (초안 모델)",
        "vllm": False,
        "check": ["Qwen3-0.6B-Q8_0.gguf"],
    },
    {
        "repo": "Qwen/Qwen3-4B-Instruct-2507",
        "file": "",
        "gb": 8.06,
        "use": "M5 ex01, ex02 (vLLM 서버)",
        "vllm": True,
        "check": ["config.json", "tokenizer.json", "tokenizer_config.json",
                  "model.safetensors.index.json",
                  "model-00001-of-00003.safetensors",
                  "model-00002-of-00003.safetensors",
                  "model-00003-of-00003.safetensors"],
    },
]


# ---------- 화면, 캐시, 디스크 ----------
def setup_output():
    """화면 출력을 UTF-8로 맞춤(어떤 터미널 설정에서도 한글이 깨지거나 멈추지 않게).

    입력: 없음
    반환: 없음
    """
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, "reconfigure"):      # 인코딩을 바꿀 수 있는 출력일 때만
            stream.reconfigure(encoding="utf-8", line_buffering=True)


def is_cached(model):
    """모델 파일이 HF 캐시에 이미 있는지 확인(내려받지 않음).

    입력: model: MODELS의 모델 한 개
    반환: True(확인할 파일이 모두 캐시에 있음) / False
    """
    for name in model["check"]:
        found = try_to_load_from_cache(model["repo"], name)   # 캐시에 있으면 파일 경로(문자열)
        if not isinstance(found, str):                         # 문자열이 아니면 캐시에 없음
            return False
    return True


def target_name(model):
    """화면에 보일 받는 대상 이름.

    입력: model: MODELS의 모델 한 개
    반환: 파일 이름
          저장소 전체를 받는 모델이면 "저장소 전체"
    """
    if model["file"] == "":
        return "저장소 전체"
    return model["file"]


def folder_bytes(folder):
    """폴더 안 모든 파일 크기의 합(하위 폴더 포함).

    입력: folder: 폴더 경로
    반환: 바이트 수(정수)
    """
    total = 0
    # 살펴볼 폴더 목록
    # 하위 폴더를 만나면 뒤에 추가
    folders = [folder]
    index = 0
    while index < len(folders):
        current = folders[index]
        index = index + 1
        for name in os.listdir(current):
            path = os.path.join(current, name)
            if os.path.isdir(path):
                folders.append(path)
            else:
                total = total + os.path.getsize(path)
    return total


def free_gb(path):
    """path가 있는 디스크의 여유 공간(GB).

    입력: path: 폴더 경로(아직 없는 폴더면 이미 있는 상위 폴더를 기준으로 봄)
    반환: 여유 공간(GB, 실수)
    """
    current = path
    while not os.path.exists(current):      # 처음 받기 전에는 캐시 폴더가 아직 없을 수 있음
        parent = os.path.dirname(current)
        if parent == current:               # 더 올라갈 상위 폴더가 없음
            break
        current = parent
    usage = shutil.disk_usage(current)      # 전체, 사용, 여유 바이트
    return usage.free / 10 ** 9             # GB = 바이트 ÷ 10^9


# ---------- 받기 ----------
def download_model(model):
    """모델 한 개를 받음(이미 받은 파일은 재사용).

    입력: model: MODELS의 모델 한 개
    반환: 결과 dict
        ok: True, False
        path: 받은 위치
        gb: 받은 크기 GB
        error: 실패 이유
    """
    try:
        if model["file"] == "":                                     # 저장소 전체
            path = snapshot_download(model["repo"])
            size = folder_bytes(path)
        else:                                                       # 파일 1개
            path = hf_hub_download(model["repo"], model["file"])
            size = os.path.getsize(path)
    except Exception as error:   # 네트워크 끊김, 디스크 가득 참 등 → 한 줄로 알리고 다음 모델로 넘어감
        reason = type(error).__name__ + " " + str(error)
        reason = reason.replace("\n", " ")
        return {"ok": False, "path": "", "gb": 0.0, "error": reason[:200]}
    return {"ok": True, "path": path, "gb": size / 10 ** 9, "error": ""}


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
    """실행 순서: 인자 → 받을 목록 → 계획 출력 → 받기 → 결과 출력 (입력: 없음 / 반환: 없음)."""
    setup_output()
    args = setup_args()
    models = setup_models(args)
    log_plan(models)
    if args.dry_run:        # 받지 않고 여기서 끝
        print("[dry-run] 받지 않고 끝냄 → 실제로 받으려면 --dry-run 을 빼고 다시 실행")
        return
    results = run_downloads(models)
    log_report(models, results)
    debug_exit_code(results)


def setup_args():
    """실행 인자 읽기 (입력: 없음 / 반환: args → args.dry_run, args.skip_vllm)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="받지 않고 목록, 크기, 캐시 상태만 출력")
    parser.add_argument("--skip-vllm", action="store_true",
                        help="vLLM용 모델(8.06GB)은 받지 않음")
    args = parser.parse_args()
    return args


def setup_models(args):
    """받을 모델 목록 정하기 (입력: args: 실행 인자 / 반환: 모델 리스트).

    - --skip-vllm이면 vLLM 서버만 쓰는 모델을 뺌
    """
    models = []
    for model in MODELS:
        if args.skip_vllm and model["vllm"]:
            continue
        models.append(model)
    return models


def log_plan(models):
    """받을 목록, 크기, 캐시 상태, 디스크 여유를 출력 (입력: models: 모델 리스트 / 반환: 없음)."""
    cache = constants.HF_HUB_CACHE      # HF 캐시 폴더(RunPod: /root/hf/hub)
    count = len(models)
    print(f"== 수업 4 실습 모델 {count}개, HF 캐시: {cache}")
    if cache.startswith("/workspace"):  # 글로벌 볼륨은 파일 잠금, rename이 안 될 수 있음
        print("[경고] HF 캐시가 /workspace(볼륨) 아래 → 받기가 실패할 수 있음")
        print("       source ~/.bashrc 후 echo $HF_HOME 이 /root/hf 인지 확인하고 pyc로 다시 실행")
    total_gb = 0.0      # 목록 전체 크기
    need_gb = 0.0       # 그중 아직 받지 않은 크기
    for i in range(count):
        model = models[i]
        number = i + 1
        repo = model["repo"]
        target = target_name(model)
        size_gb = model["gb"]
        total_gb = total_gb + size_gb
        state = "캐시에 있음"
        if not is_cached(model):
            state = "받을 것"
            need_gb = need_gb + size_gb
        # {size_gb:5.2f} = 소수 둘째 자리까지, 5칸에 맞춰 표시
        line = f" {number}. {repo}, {target}, {size_gb:5.2f} GB"
        line = line + f", {state}, {model['use']}"
        print(line)
    free = free_gb(cache)
    # {free:.1f} = 소수 첫째 자리까지 표시
    print(f"합 {total_gb:.2f} GB, 이 중 받을 양 {need_gb:.2f} GB, 디스크 여유 {free:.1f} GB")
    if need_gb > 0 and free < need_gb + MARGIN_GB:
        print("[경고] 디스크 여유가 받을 양보다 적음 → 들어가는 모델만 받고 나머지는 건너뜀")
        print("       확인: df -h /root, 강사에게 알림(Container Disk 확장)")


def run_downloads(models):
    """모델을 차례로 받음 (입력: models: 모델 리스트 / 반환: 결과 리스트, models와 같은 순서).

    - 받기 전에 디스크 여유를 보고, 모자란 모델은 받지 않고 건너뜀
    """
    cache = constants.HF_HUB_CACHE
    count = len(models)
    results = []
    for i in range(count):
        model = models[i]
        number = i + 1
        repo = model["repo"]
        target = target_name(model)
        size_gb = model["gb"]
        label = f"{number}/{count} {repo}, {target}"
        cached = is_cached(model)
        if not cached and free_gb(cache) < size_gb + MARGIN_GB:   # 받을 자리가 모자람
            print(f"[건너뜀] {label}, 디스크 여유 부족", flush=True)
            results.append({"ok": False, "path": "", "gb": 0.0, "error": "디스크 여유 부족"})
            continue
        if cached:
            print(f"[재사용] {label}", flush=True)
        else:
            print(f"[받는 중] {label}, {size_gb:.2f} GB", flush=True)
        result = download_model(model)
        results.append(result)
    return results


def log_report(models, results):
    """받은 위치, 크기와 받지 못한 모델의 조치를 출력 (입력: models, results / 반환: 없음)."""
    print("== 결과")
    total_gb = 0.0
    failed = 0
    for i in range(len(models)):
        repo = models[i]["repo"]
        result = results[i]
        if result["ok"]:
            size_gb = result["gb"]
            total_gb = total_gb + size_gb
            print(f"[OK]   {repo}, {size_gb:.2f} GB, {result['path']}")
        else:
            failed = failed + 1
            print(f"[실패] {repo}, {result['error']}")
    print(f"합 {total_gb:.2f} GB")
    if failed == 0:
        print("다음: pyc ex00_env_check.py")
        return
    print(f"받지 못한 모델 {failed}개 → 조치")
    print("  - 네트워크 오류: pyc tools_fetch.py 다시 실행(받은 부분은 이어서 받음)")
    print("  - 디스크 여유 부족: df -h /root 확인, 강사에게 알림(Container Disk 확장)")
    print("  - vLLM 없이 진행: pyc tools_fetch.py --skip-vllm (8.06GB 제외)")


def debug_exit_code(results):
    """모두 받았으면 0, 하나라도 받지 못했으면 1로 종료 (입력: results / 반환: 없음)."""
    exit_code = 0
    for result in results:
        if not result["ok"]:
            exit_code = 1
    sys.exit(exit_code)


# 이 파일을 직접 실행했을 때만 main()을 부름 (다른 파일에서 import하면 실행하지 않음)
if __name__ == "__main__":
    main()
