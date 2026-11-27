"""ex03 오프라인 반입과 설치 검증: 잠금, 휠 묶음, 해시 목록, 폐쇄망 설치 (M6 실습 3)

학습 목표
- 외부망(인터넷 되는 곳)에서 폐쇄망으로 가져갈 묶음을 만듦
  - ① 의존성 잠금: 게이트웨이(ex02)가 쓰는 패키지의 정확한 버전 목록(req.txt)
  - ② 휠 묶음(wheelhouse): 그 버전의 설치 파일(.whl)을 모두 내려받음
  - ③ 해시 목록(MANIFEST.json): 휠과 모델 파일마다 SHA256
- 폐쇄망 쪽에서 네트워크 없이 확인
  - ④ 인덱스, 캐시 없이(--offline --no-index) 새 venv에 휠 묶음만으로 설치
  - ⑤ 해시 대조로 손상, 변조 확인
  - ⑥ HF_HUB_OFFLINE=1에서 모델 파일을 캐시만으로 찾음
- 부정 시험: 1바이트 바꾼 휠을 해시가 잡아내는지, 묶음에 없는 패키지 설치가 정말 실패하는지
- 대상 플랫폼: 실행한 컴퓨터와 같게 받음(Linux는 manylinux 휠, Windows는 win_amd64 휠)

TODO (q에서 비우는 함수 3개, 잠금, 내려받기, venv 만들기, 부정 시험, 저장, 판정은 제공)
- TODO(1) file_sha256: 파일을 1 MiB씩 읽어 SHA256 해시를 구함
- TODO(2) offline_install_command: 휠 묶음만 보고 설치하는 명령(--offline --no-index --find-links)
- TODO(3) find_mismatches: 해시 목록과 지금 파일의 해시를 대조해 다른 파일 이름을 모음

- 기호
  외부망: 인터넷에 접속되는 쪽(묶음을 만드는 곳)
  폐쇄망: 인터넷이 막힌 쪽(묶음을 가져가 설치하는 곳)
  잠금(lock): 설치할 패키지와 그 의존 패키지의 정확한 버전을 적어 둔 목록
  휠(.whl): 미리 빌드된 파이썬 패키지 설치 파일
  wheelhouse: 휠을 모아 둔 폴더
  SHA256: 파일 내용으로 만드는 64글자 지문(1바이트만 바뀌어도 전혀 다른 값)
  해시: 위와 같은 지문 값
  MANIFEST: 파일 이름과 해시를 적은 목록
  venv: 프로젝트마다 따로 두는 파이썬 설치 폴더
  인덱스: 패키지를 내려받는 서버(PyPI)
  HF_HUB_OFFLINE: 1이면 Hugging Face 허브에 접속하지 않고 캐시만 씀
  UV_OFFLINE: 1이면 uv가 네트워크를 쓰지 않음
  manylinux: 여러 Linux 배포판에서 쓰는 휠 플랫폼 이름
  win_amd64: 64비트 Windows 휠 플랫폼 이름
  MiB: 2^20바이트
  MB: 10^6바이트
  model_type: 모델 config.json에 적힌 모델 종류(bge-reranker-v2-m3는 xlm-roberta)
실행: pyc ex03_offline_bundle_q.py   (GPU 불필요, 인터넷 필요, 1분 이내)
      작업 폴더: week5/_offline_tmp, RunPod에서는 /root/_offline_tmp (끝나면 지워도 됨)
      환경 변수(선택): AX_RERANK (해시 목록을 만들 모델, 기본 BAAI/bge-reranker-v2-m3)
      컨테이너 이미지 반입은 Docker가 있는 서버에서
        docker save vllm/vllm-openai:v0.30.0 -o vllm.tar
        docker load -i vllm.tar
산출: results/ex03_offline_bundle.json
"""

import hashlib
import os
import shutil
import subprocess
import sys
import time

import axlab_common as ax   # HF 캐시 위치를 먼저 정함 → huggingface_hub보다 앞에서 불러옴

from huggingface_hub import hf_hub_download

WORK = os.path.join(ax.HERE, "_offline_tmp")          # 작업 폴더
if ax.HERE.startswith("/workspace") and os.access("/root", os.W_OK):   # RunPod일 때만
    # 볼륨(/workspace)에서는 파일 권한을 바꿀 수 없어 휠 받기와 venv 만들기가 실패함
    # → 작업 폴더만 컨테이너 디스크(/root)에 둠 (결과 파일은 그대로 week5/results)
    WORK = os.path.join("/root", "_offline_tmp")
WHEELHOUSE = os.path.join(WORK, "wheelhouse")         # 휠 묶음 폴더
REQUIREMENTS = ["fastapi", "uvicorn", "requests"]     # 게이트웨이(ex02) 실행에 필요한 패키지만 반입
MODEL_REPO = ax.env_or_default("AX_RERANK", "BAAI/bge-reranker-v2-m3")   # 해시 목록을 만들 모델
PYTHON_VERSION = "3.12"
UV = ax.env_or_default("UV", "uv")   # uv 실행 파일(uv run이 환경 변수 UV에 경로를 넣어 줌)
CHUNK_SIZE = 2 ** 20   # 해시를 구할 때 한 번에 읽는 크기(1 MiB)


def file_sha256(path):
    """파일의 SHA256 해시를 구함(큰 파일도 메모리를 적게 쓰도록 나눠 읽음).

    입력: path: 파일 경로
    반환: 해시(16진수 64글자 문자열)
    """
    # TODO(1): 파일을 CHUNK_SIZE씩 읽어 해시에 차례로 넣고, 다 읽으면 16진수 글자로
    #   힌트: 쓰는 도구
    #         hashlib.sha256() = 빈 해시 계산기
    #         계산기.update(바이트) = 읽은 조각을 계산기에 넣음
    #         계산기.hexdigest() = 지금까지 넣은 내용의 해시(16진수 64글자)
    #         open(path, "rb") = 파일을 글자가 아닌 바이트로 엶
    #         f.read(크기) = 그 크기만큼 읽음, 파일 끝에서는 빈 바이트 b""
    #   힌트: ① digest에 hashlib.sha256()을 넣음
    #         ② 파일 열기: with open(path, "rb") as f:
    #         ③ 루프 틀: while True:                                  ← 파일 끝까지 되풀이
    #         ④ 루프 안: block에 f.read(CHUNK_SIZE)를 넣음
    #                    block이 b""이면 break                         ← 파일 끝
    #                    digest.update(block)                         ← 읽은 조각을 해시에 더함
    #         ⑤ 루프가 끝나면 digest.hexdigest()를 return
    #   힌트: 나눠 읽으면 수 GB 모델 파일도 메모리를 1 MiB만 씀
    #   힌트: 결과는 64글자 문자열, 같은 파일이면 몇 번을 구해도 같은 값
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(CHUNK_SIZE)   # 1 MiB씩 읽음
            if block == b"":   # 파일 끝
                break
            digest.update(block)
    return digest.hexdigest()


def offline_install_command(python_path):
    """휠 묶음만 보고 설치하는 uv 명령을 만듦(폐쇄망 설치).

    입력: python_path: 설치할 venv의 파이썬 경로
    반환: 명령 리스트
    """
    # TODO(2): 네트워크 끔(--offline), 인덱스 안 씀(--no-index), 휠 폴더(--find-links), 잠금 목록(-r)
    #   힌트: 터미널 명령
    #         uv pip install --python <venv 파이썬> --offline --no-index
    #                        --find-links <휠 폴더> -r <잠금 목록>
    #   힌트: ① command에 위 명령을 리스트로 담음 (빈칸마다 끊어 한 칸씩)
    #            맨 앞 uv 자리는 상수 UV
    #            <venv 파이썬>은 python_path
    #            <휠 폴더>는 WHEELHOUSE
    #            <잠금 목록>은 os.path.join(WORK, "req.txt")
    #         ② command를 return
    #   힌트: --offline: 네트워크를 쓰지 않음
    #         --no-index: PyPI 같은 인덱스를 보지 않음
    #         --find-links: 이 폴더의 휠에서만 찾음
    #         -r: 잠금 목록대로 설치
    #   힌트: 실행하면 화면의 $ 줄에 아래 꼴의 명령이 나옴
    #         … pip install --python … --offline --no-index --find-links … -r …req.txt
    command = [UV, "pip", "install", "--python", python_path,
               "--offline", "--no-index",
               "--find-links", WHEELHOUSE,
               "-r", os.path.join(WORK, "req.txt")]
    return command


def find_mismatches(expected, folder):
    """해시 목록과 지금 파일의 해시를 대조.

    입력
      expected: 해시 목록 dict(파일 이름 → 해시)
      folder: 파일이 있는 폴더
    반환: 해시가 다르거나 파일이 없는 이름의 리스트(모두 같으면 빈 리스트)
    """
    # TODO(3): 이름마다 지금 해시를 구해 목록의 해시와 다르면 리스트에 넣음
    #   힌트: expected = 해시 목록 dict (파일 이름 → 해시)
    #         예) {"a.whl": "3f2a…", "b.whl": "9c01…"}
    #         expected[name] = 목록에 적힌 해시
    #         file_sha256(경로) = 지금 파일의 해시 (TODO(1))
    #   힌트: ① mismatches를 빈 리스트로 둠
    #         ② 루프 틀: for name in expected:                        ← name = 파일 이름
    #         ③ 루프 안: path에 os.path.join(folder, name)을 넣음
    #                    os.path.isfile(path)가 False이면 mismatches에 name을 append하고 continue
    #                    file_sha256(path)가 expected[name]과 다르면(!=) mismatches에 name을 append
    #         ④ 루프가 끝나면 mismatches를 return
    #   힌트: 빠진 파일도 불일치로 셈
    #         없는 파일의 해시를 구하려 하면 오류로 멈추므로 파일이 있는지 먼저 확인
    #   힌트: 실행하면 해시가 다른 휠 [], 해시가 다른 모델 파일 [], 변조 탐지 True
    mismatches = []
    for name in expected:
        path = os.path.join(folder, name)
        if not os.path.isfile(path):   # 빠진 파일도 불일치
            mismatches.append(name)
            continue
        if file_sha256(path) != expected[name]:
            mismatches.append(name)
    return mismatches


def target_platform():
    """휠을 받을 대상 플랫폼(실행한 컴퓨터와 같게).

    입력: 없음
    반환: dict
      resolve: uv pip compile의 --python-platform 값
      wheel_tags: pip download의 --platform 값 리스트
    """
    if sys.platform == "win32":
        return {"resolve": "windows", "wheel_tags": ["win_amd64"]}
    return {"resolve": "x86_64-manylinux_2_28",
            "wheel_tags": ["manylinux_2_28_x86_64", "manylinux2014_x86_64"]}


def snapshot_files(folder):
    """모델 폴더 안의 파일을 모두 찾음(하위 폴더 포함).

    입력: folder: 모델 스냅숏 폴더
    반환: 상대 경로 리스트(구분자 /, 이름 순)
    """
    names = []
    for entry in os.walk(folder):   # entry = (폴더, 하위 폴더 목록, 파일 목록)
        current = entry[0]
        for file_name in entry[2]:
            full_path = os.path.join(current, file_name)
            relative = os.path.relpath(full_path, folder)
            names.append(relative.replace("\\", "/"))   # Windows 구분자 \ 를 /로 맞춤
    return sorted(names)


def hash_folder(folder, names):
    """파일마다 SHA256을 구해 해시 목록을 만듦.

    입력
      folder: 폴더
      names: 그 안의 파일 이름(상대 경로) 리스트
    반환: dict(파일 이름 → 해시)
    """
    hashes = {}
    for name in names:
        hashes[name] = file_sha256(os.path.join(folder, name))   # TODO(1)
    return hashes


def offline_env():
    """폐쇄망을 흉내 내는 환경 변수(네트워크, 캐시를 쓰지 않음).

    입력: 없음
    반환: 환경 변수 dict(지금 환경의 사본 + 3개)
    """
    env = dict(os.environ)
    env["UV_OFFLINE"] = "1"       # uv가 네트워크를 쓰지 않음
    env["HF_HUB_OFFLINE"] = "1"   # Hugging Face 허브에 접속하지 않음
    env["UV_NO_CACHE"] = "1"      # uv 캐시에 남은 패키지도 쓰지 않음(휠 묶음만)
    return env


def return_code(command, env):
    """명령을 실행하고 종료 코드만 돌려줌(실패해야 맞는 시험에 씀).

    입력
      command: 명령 리스트
      env: 환경 변수 dict
    반환: 종료 코드(0이면 성공)
    """
    print("$", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", env=env)
    return result.returncode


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
    """외부망 묶기 → 폐쇄망 설치와 검증 → 저장 → 판정.

    입력: 없음
    반환: 없음
    """
    start = time.time()
    outside = run_outside()   # TODO(1)
    inside = run_inside(outside["snapshot"])   # TODO(1), TODO(2), TODO(3)
    report = {"outside": outside, "inside": inside, "seconds": round(time.time() - start, 1)}
    log_report(report)
    ax.save_json(report, ax.result_path("ex03_offline_bundle.json"))
    debug_check(report)


def run_outside():
    """외부망: 잠금 → 휠 내려받기 → 모델 해시 목록.

    입력: 없음
    반환: 묶음 요약 dict(휠 수, 크기, 모델 파일 수, 리비전, 스냅숏 폴더)
    """
    if os.path.isdir(WORK):   # 지난 실행의 작업 폴더를 지우고 새로 시작
        shutil.rmtree(WORK)
    os.makedirs(WHEELHOUSE)
    platform = target_platform()
    requirements_in = os.path.join(WORK, "req.in")
    requirements_txt = os.path.join(WORK, "req.txt")
    with open(requirements_in, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(REQUIREMENTS) + "\n")
    # ① 잠금: 의존 패키지까지 정확한 버전을 정함
    ax.run([UV, "pip", "compile", requirements_in, "-o", requirements_txt,
            "--python-version", PYTHON_VERSION, "--python-platform", platform["resolve"], "-q"])
    # ② 휠 묶음: 대상 플랫폼의 휠만 받음(소스 빌드 금지 --only-binary)
    command = [UV, "tool", "run", "pip", "download", "-r", requirements_txt, "-d", WHEELHOUSE,
               "--only-binary=:all:", "--python-version", PYTHON_VERSION, "-q"]
    for tag in platform["wheel_tags"]:
        command.append("--platform")
        command.append(tag)
    ax.run(command)
    # ③ 해시 목록: 휠과 모델 파일마다 SHA256
    # 캐시에 있는 config.json의 위치로 모델 폴더(스냅숏)를 찾음
    # (local_files_only: 허브에 묻지 않고 캐시만 봄, 실습에 필요한 파일만 받아 둔 모델도 됨)
    config_path = hf_hub_download(MODEL_REPO, "config.json", local_files_only=True)
    snapshot = os.path.dirname(config_path)
    model_names = snapshot_files(snapshot)
    wheel_names = sorted(os.listdir(WHEELHOUSE))
    manifest = {"model": MODEL_REPO, "revision": os.path.basename(snapshot),
                "model_files": hash_folder(snapshot, model_names),
                "wheels": hash_folder(WHEELHOUSE, wheel_names)}
    ax.save_json(manifest, os.path.join(WORK, "MANIFEST.json"))
    size = 0
    for name in wheel_names:   # 휠 묶음 전체 바이트
        size = size + os.path.getsize(os.path.join(WHEELHOUSE, name))
    return {"platform": platform["wheel_tags"][0], "n_wheels": len(wheel_names),
            "wheelhouse_mb": round(size / 10 ** 6, 2), "model": MODEL_REPO,
            "n_model_files": len(model_names), "revision": manifest["revision"],
            "snapshot": snapshot}


def run_inside(snapshot):
    """폐쇄망: 휠 묶음만으로 새 venv에 설치하고 해시, 모델, 부정 시험으로 확인.

    입력: snapshot: 모델 스냅숏 폴더
    반환: 검증 결과 dict
    """
    env = offline_env()
    venv = os.path.join(WORK, ".venv-offline")
    ax.run([UV, "venv", venv, "--python", PYTHON_VERSION, "-q"], env=env)
    python_path = os.path.join(venv, "bin", "python")
    if sys.platform == "win32":   # venv 안 파이썬 위치는 운영체제마다 다름
        python_path = os.path.join(venv, "Scripts", "python.exe")
    # ④ 네트워크 없이 설치
    start = time.time()
    ax.run(offline_install_command(python_path), env=env)   # TODO(2)
    install_sec = time.time() - start
    code = "import fastapi, uvicorn, requests; "
    code = code + "print(fastapi.__version__, uvicorn.__version__, requests.__version__)"
    versions = ax.run([python_path, "-c", code], env=env)
    # ⑤ 해시 대조
    manifest = ax.load_json(os.path.join(WORK, "MANIFEST.json"))
    bad_wheels = find_mismatches(manifest["wheels"], WHEELHOUSE)   # TODO(3)
    bad_model = find_mismatches(manifest["model_files"], snapshot)   # TODO(3)
    # ⑥ HF_HUB_OFFLINE=1에서 캐시만으로 config.json을 찾아 model_type을 읽음
    code = "import json; from huggingface_hub import hf_hub_download; "
    code = code + f"path = hf_hub_download('{MODEL_REPO}', 'config.json'); "
    code = code + "f = open(path, encoding='utf-8'); "
    code = code + "print(json.load(f)['model_type'])"
    output = ax.run([sys.executable, "-c", code], env=env)
    lines = output.strip().split("\n")
    model_type = lines[-1].strip()   # 마지막 줄([-1]은 마지막 것) = 출력한 model_type
    # 부정 시험 1: 휠 하나의 끝에 1바이트를 덧붙인 사본 → 해시가 달라져야 함
    first_wheel = sorted(manifest["wheels"])[0]
    tampered_dir = os.path.join(WORK, "tampered")
    os.makedirs(tampered_dir)
    with open(os.path.join(WHEELHOUSE, first_wheel), "rb") as f:
        data = f.read()
    with open(os.path.join(tampered_dir, first_wheel), "wb") as f:
        f.write(data + b"x")
    tampered = find_mismatches({first_wheel: manifest["wheels"][first_wheel]}, tampered_dir)
    # 부정 시험 2: 묶음에 없는 패키지(rich)를 오프라인으로 설치 → 실패해야 함
    missing = [UV, "pip", "install", "--python", python_path, "--offline", "--no-index",
               "--find-links", WHEELHOUSE, "rich"]
    missing_code = return_code(missing, env)
    return {"install_sec": round(install_sec, 2), "versions": versions.strip(),
            "bad_wheels": bad_wheels, "bad_model_files": bad_model,
            "offline_model_type": model_type, "tamper_detected": len(tampered) == 1,
            "missing_pkg_blocked": missing_code != 0}


def log_report(report):
    """묶음 요약과 검증 결과를 출력.

    입력: report: 결과 dict
    반환: 없음
    """
    outside = report["outside"]
    inside = report["inside"]
    print("\n외부망 묶음")
    print("  플랫폼:", outside["platform"])
    print("  휠:", outside["n_wheels"], "개,", outside["wheelhouse_mb"], "MB")
    print("  모델:", outside["model"], "파일", outside["n_model_files"], "개")
    print("폐쇄망 확인")
    print("  설치 시간:", inside["install_sec"], "초")
    print("  설치된 버전(fastapi, uvicorn, requests):", inside["versions"])
    print("  해시가 다른 휠:", inside["bad_wheels"])
    print("  해시가 다른 모델 파일:", inside["bad_model_files"])
    print("  오프라인 모델 종류:", inside["offline_model_type"])
    print("  변조 탐지:", inside["tamper_detected"])
    print("  없는 패키지 설치 막힘:", inside["missing_pkg_blocked"])
    print("전체", report["seconds"], "초")


def debug_check(report):
    """판정.

    입력: report: 결과 dict
    반환: 없음(어기면 AssertionError)
    """
    outside = report["outside"]
    inside = report["inside"]
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert outside["n_wheels"] > 0, "휠을 하나 이상 받아야 함"
    assert outside["n_model_files"] > 0, "모델 파일이 캐시에 있어야 함(tools_fetch.py)"
    assert inside["bad_wheels"] == [], "휠 해시가 모두 같아야 함"
    assert inside["bad_model_files"] == [], "모델 파일 해시가 모두 같아야 함"
    assert inside["tamper_detected"], "1바이트 바뀐 휠을 해시로 잡아야 함"
    assert inside["missing_pkg_blocked"], "묶음에 없는 패키지는 오프라인 설치가 실패해야 함"
    assert inside["offline_model_type"] != "", "오프라인에서 모델 config.json을 읽어야 함"
    print("[PASS] ex03")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
