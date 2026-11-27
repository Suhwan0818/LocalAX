"""ex01 컨테이너 배포 파일 검사: compose 규칙 검사와 docker run 명령 만들기 (M6 실습 1)

학습 목표
- 배포 파일(deploy/compose.yaml)이 운영 규칙 8개를 지키는지 코드로 검사
  - 이미지 태그 고정, GPU 예약, 헬스체크, 가중치 읽기 전용 볼륨
  - HF_HUB_OFFLINE=1, 엔진 포트는 127.0.0.1에만, 공유 메모리, 게이트웨이는 엔진 healthy 뒤 기동
- compose의 엔진 서비스 설정을 같은 뜻의 docker run 명령으로 바꿔 보며 두 형식을 대응
- 일부러 규칙을 깨뜨린 설정을 넣어 검사기가 그 규칙만 잡아내는지 확인
- GPU, Docker 없이 1초 안에 끝남

TODO (q에서 비우는 함수 3개, 파일 읽기, 나머지 규칙 6개, 출력, 저장, 판정은 제공)
- TODO(1) rule_image_pinned: 이미지 태그가 고정돼 있는지(태그 없음, latest면 실패)
- TODO(2) rule_ports_local: 엔진 포트가 모두 127.0.0.1에만 열려 있는지
- TODO(3) to_docker_run: 엔진 서비스 설정을 docker run 명령으로 바꿈

- 기호
  compose: 컨테이너 여러 개를 한 파일(YAML)로 정의하고 함께 켜는 Docker 도구
  YAML: 들여쓰기로 값을 적는 설정 파일 형식
  서비스: compose 파일 안의 컨테이너 하나의 설정(vllm, gateway)
  이미지: 컨테이너를 만드는 틀(이름:태그)
  태그: 이미지의 버전 이름(예: v0.30.0), latest는 바뀌는 이름이라 금지
  볼륨: 호스트 폴더를 컨테이너 안에 붙이는 것(호스트:컨테이너:ro)
  ro: 읽기 전용(read only)
  포트 바인딩: 주소:호스트 포트:컨테이너 포트
  127.0.0.1: 같은 컴퓨터 안에서만 접속되는 주소
  healthy: 헬스체크(/health)를 통과한 상태
  ipc: 프로세스 사이 공유 메모리 설정(host면 호스트와 같이 씀)
  shm_size: 컨테이너의 공유 메모리 크기
  HF_HUB_OFFLINE: 1이면 Hugging Face 허브에 접속하지 않음
  -e, -v, -p: docker run의 환경 변수, 볼륨, 포트 옵션
실행: pyc ex01_container_check_q.py   (GPU, Docker 불필요)
      pyc ex01_container_check_q.py --live
          (Docker와 GPU가 있는 Linux 서버에서만 실제로 켬, RunPod Pod에는 Docker가 없어 안내만 출력)
산출: results/ex01_container_check.json
"""

import argparse
import os

import requests
import yaml

import axlab_common as ax
import serving_utils

COMPOSE_PATH = os.path.join(ax.DEPLOY, "compose.yaml")   # 검사할 배포 파일
ENGINE_URL = "http://127.0.0.1:8000"   # compose가 켠 vLLM 엔진 주소(--live에서만 씀)


def rule_image_pinned(service):
    """규칙 1: 이미지 태그 고정.

    입력: service: 엔진 서비스 설정 dict
    반환: 규칙 결과 dict
      name: 규칙 이름
      ok: True(지킴) / False(어김)
      info: 화면에 함께 보일 값(이미지 이름)
    """
    # TODO(1): 이미지 이름에 태그가 있고 latest가 아니면 통과
    #   힌트: service = 엔진 서비스 설정 dict
    #         service["image"] = 이미지 이름 (예: "vllm/vllm-openai:v0.30.0")
    #         ":" 뒤의 글이 태그, ":"가 없으면 태그가 없는 이름
    #   힌트: ① image에 service["image"]를 넣음
    #         ② ok를 True로 둠                                       ← 통과에서 시작
    #         ③ image 안에 ":"가 없으면(not in) ok에 False를 넣음      ← 태그 없음
    #         ④ image가 ":latest"로 끝나면(endswith) ok에 False를 넣음
    #         ⑤ 키가 name, ok, info인 dict를 return
    #            name은 "이미지 태그 고정(latest, 태그 없음 금지)", info는 image
    #   힌트: 태그가 없으면 latest로 받아짐
    #         latest는 받을 때마다 내용이 바뀔 수 있어 금지
    #   힌트: 실행하면 deploy/compose.yaml은 [OK ], 깨뜨린 설정(…:latest)은 [NG ]
    image = service["image"]
    ok = True
    if ":" not in image:   # 태그 없음
        ok = False
    if image.endswith(":latest"):
        ok = False
    return {"name": "이미지 태그 고정(latest, 태그 없음 금지)", "ok": ok, "info": image}


def rule_ports_local(service):
    """규칙 6: 엔진 포트는 127.0.0.1에만 바인딩.

    입력: service: 엔진 서비스 설정 dict
    반환: 규칙 결과 dict(name, ok, info)
    """
    # TODO(2): 포트가 하나라도 127.0.0.1 밖에 열리면 실패
    #   힌트: service["ports"] = 포트 글자의 리스트 (예: ["127.0.0.1:8000:8000"])
    #         포트 글자 = '주소:호스트 포트:컨테이너 포트'
    #         주소를 안 적은 "8000:8000"은 모든 주소(0.0.0.0)에 열림
    #   힌트: ① ports를 빈 리스트로 두고, service에 "ports" 키가 있으면 service["ports"]를 넣음
    #         ② ok를 True로 둠
    #         ③ 루프 틀: for port in ports:                           ← port = 포트 글자 하나
    #         ④ 루프 안: port가 "127.0.0.1:"로 시작하지 않으면(startswith) ok에 False를 넣음
    #         ⑤ 키가 name, ok, info인 dict를 return
    #            name은 "엔진 포트는 127.0.0.1에만 바인딩", info는 str(ports)
    #   힌트: 엔진 포트가 밖에 열리면 게이트웨이를 거치지 않고 엔진에 바로 접속할 수 있음
    #   힌트: 실행하면 deploy/compose.yaml은 [OK ], 깨뜨린 설정(8000:8000)은 [NG ]
    ports = []
    if "ports" in service:
        ports = service["ports"]
    ok = True
    for port in ports:
        if not port.startswith("127.0.0.1:"):   # 주소가 없으면 모든 주소에 열림
            ok = False
    return {"name": "엔진 포트는 127.0.0.1에만 바인딩", "ok": ok, "info": str(ports)}


def to_docker_run(service):
    """엔진 서비스 설정을 같은 뜻의 docker run 명령 한 줄로 바꿈.

    입력: service: 엔진 서비스 설정 dict
    반환: 명령 문자열
      docker run -d --name vllm --gpus all --ipc=host -e … -v … -p … 이미지 엔진옵션…
    """
    # TODO(3): environment → -e, volumes → -v, ports → -p, 끝에 이미지와 command
    #   힌트: service의 키와 docker run 옵션의 대응
    #         environment(dict, 이름 → 값) → -e 이름=값
    #         volumes(리스트) → -v 항목
    #         ports(리스트) → -p 항목
    #         image(글자) → 옵션 뒤에 이미지 이름
    #         command(리스트) → 이미지 이름 뒤에 엔진 옵션
    #   힌트: ① parts에 ["docker run -d --name vllm --gpus all --ipc=host"]를 넣음
    #            ← 명령 조각을 모을 리스트 (이름, GPU, 공유 메모리는 고정)
    #         ② environment에 service["environment"]를 넣음
    #            루프 틀: for key in environment:                     ← key = 환경 변수 이름
    #            루프 안: parts에 f"-e {key}={environment[key]}"를 append
    #         ③ 루프 틀: for volume in service["volumes"]:
    #            루프 안: parts에 f"-v {volume}"을 append
    #         ④ service["ports"]도 같은 방법으로 "-p"를 붙여 append
    #         ⑤ parts에 service["image"]를 append
    #         ⑥ service["command"]의 항목을 하나씩 parts에 append
    #         ⑦ " ".join(parts)를 return                              ← 조각을 칸 하나로 이어 붙인 글
    #   힌트: docker run은 이미지 이름 뒤의 글을 엔진 옵션으로 넘김
    #         → command 항목은 이미지 이름 뒤에 둠
    #   힌트: 실행하면 아래 꼴의 명령이 나옴
    #         docker run -d --name vllm --gpus all --ipc=host -e HF_HUB_OFFLINE=1 …
    #         -v /srv/models:/models:ro -p 127.0.0.1:8000:8000 vllm/vllm-openai:v0.30.0 --model=…
    parts = ["docker run -d --name vllm --gpus all --ipc=host"]
    environment = service["environment"]
    for key in environment:
        parts.append(f"-e {key}={environment[key]}")
    for volume in service["volumes"]:
        parts.append(f"-v {volume}")
    for port in service["ports"]:
        parts.append(f"-p {port}")
    parts.append(service["image"])
    for option in service["command"]:   # 이미지 뒤의 글은 엔진 옵션
        parts.append(option)
    return " ".join(parts)


def read_value(settings, keys):
    """중첩된 dict에서 키를 차례로 따라가 값을 꺼냄.

    입력
      settings: 설정 dict
      keys: 따라갈 키 리스트(예: ["deploy", "resources"])
    반환: 값, 중간에 키가 없으면 None
    """
    value = settings
    for key in keys:
        if key not in value:
            return None
        value = value[key]
    return value


def rule_gpu(service):
    """규칙 2: GPU 예약(driver nvidia).

    입력: service: 엔진 서비스 설정 dict
    반환: 규칙 결과 dict(name, ok, info)
    """
    devices = read_value(service, ["deploy", "resources", "reservations", "devices"])
    if devices is None:
        devices = []
    ok = False
    for device in devices:   # 장치 중 하나라도 driver가 nvidia면 통과
        if read_value(device, ["driver"]) == "nvidia":
            ok = True
    return {"name": "GPU 예약(driver nvidia)", "ok": ok, "info": str(devices)}


def rule_healthcheck(service):
    """규칙 3: 헬스체크 명령에 /health가 있음.

    입력: service: 엔진 서비스 설정 dict
    반환: 규칙 결과 dict(name, ok, info)
    """
    test = read_value(service, ["healthcheck", "test"])
    if test is None:
        test = []
    command = " ".join(test)   # 예: "CMD curl -fsS http://localhost:8000/health"
    ok = "/health" in command
    return {"name": "헬스체크(/health)", "ok": ok, "info": ""}


def rule_model_volume(service):
    """규칙 4: 가중치는 /models에 읽기 전용(:ro) 볼륨으로 붙임.

    입력: service: 엔진 서비스 설정 dict
    반환: 규칙 결과 dict(name, ok, info)
    """
    volumes = read_value(service, ["volumes"])
    if volumes is None:
        volumes = []
    ok = False
    for volume in volumes:   # 하나라도 /models를 :ro로 붙였으면 통과
        if volume.endswith(":ro") and "/models" in volume:
            ok = True
    return {"name": "가중치는 볼륨으로(읽기 전용)", "ok": ok, "info": ""}


def rule_offline(service):
    """규칙 5: HF_HUB_OFFLINE=1.

    입력: service: 엔진 서비스 설정 dict
    반환: 규칙 결과 dict(name, ok, info)
    """
    value = read_value(service, ["environment", "HF_HUB_OFFLINE"])
    ok = str(value) == "1"   # YAML에서 "1"과 1 어느 쪽으로 적어도 통과
    return {"name": "HF_HUB_OFFLINE=1", "ok": ok, "info": ""}


def rule_shared_memory(service):
    """규칙 7: 공유 메모리(ipc host 또는 shm_size).

    입력: service: 엔진 서비스 설정 dict
    반환: 규칙 결과 dict(name, ok, info)
    """
    ok = False
    if read_value(service, ["ipc"]) == "host":
        ok = True
    if "shm_size" in service:
        ok = True
    return {"name": "공유 메모리(ipc host 또는 shm_size)", "ok": ok, "info": ""}


def rule_gateway_waits(spec):
    """규칙 8: 게이트웨이는 엔진이 healthy가 된 뒤에 켬.

    입력: spec: compose 파일 전체 dict
    반환: 규칙 결과 dict(name, ok, info)
    """
    condition = read_value(spec, ["services", "gateway", "depends_on", "vllm", "condition"])
    ok = condition == "service_healthy"
    return {"name": "게이트웨이는 엔진 healthy 후 기동", "ok": ok, "info": ""}


def lint(spec):
    """규칙 8개를 차례로 검사.

    입력: spec: compose 파일 전체 dict
    반환: 규칙 결과 dict의 리스트(규칙 번호 순)
    """
    service = spec["services"]["vllm"]   # 검사 대상 = 엔진 서비스
    checks = []
    checks.append(rule_image_pinned(service))   # TODO(1)
    checks.append(rule_gpu(service))
    checks.append(rule_healthcheck(service))
    checks.append(rule_model_volume(service))
    checks.append(rule_offline(service))
    checks.append(rule_ports_local(service))   # TODO(2)
    checks.append(rule_shared_memory(service))
    checks.append(rule_gateway_waits(spec))
    return checks


def count_failed(checks):
    """어긴 규칙 수.

    입력: checks: 규칙 결과 dict의 리스트
    반환: ok가 False인 규칙 수
    """
    failed = 0
    for check in checks:
        if not check["ok"]:
            failed = failed + 1
    return failed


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
    """규칙 검사 → docker run 명령 → 깨뜨린 설정 검사 → (--live) 실제 기동 → 저장 → 판정.

    입력: 없음(실행 인자)
    반환: 없음
    """
    args = setup_args()
    spec = setup_load(COMPOSE_PATH)
    checks = lint(spec)   # TODO(1), TODO(2)
    log_checks(checks)
    command = to_docker_run(spec["services"]["vllm"])   # TODO(3)
    print("\n같은 뜻의 docker run 명령")
    print(command)
    broken_checks = run_broken_spec()   # TODO(1), TODO(2)
    report = {"checks": setup_rows(checks), "docker_run": command,
              "docker_available": ax.command_exists("docker"),
              "broken_failed": count_failed(broken_checks)}
    if args.live:
        report["live"] = run_live()
    save_report(report)
    debug_check(checks, broken_checks)


def setup_args():
    """실행 인자 읽기.

    입력: 없음
    반환: 인자(args.live: Docker로 실제로 켜 볼지)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    return parser.parse_args()


def setup_load(path):
    """compose 파일을 읽어 dict로 바꿈.

    입력: path: 파일 경로
    반환: compose 파일 전체 dict
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)   # safe_load: 설정 값만 읽고 코드는 실행하지 않음


def setup_rows(checks):
    """JSON에 저장할 행(규칙 이름, 통과 여부)만 남김.

    입력: checks: 규칙 결과 dict의 리스트
    반환: {"name", "ok"} dict의 리스트
    """
    rows = []
    for check in checks:
        rows.append({"name": check["name"], "ok": check["ok"]})
    return rows


def log_checks(checks):
    """규칙마다 [OK ] 또는 [NG ]를 붙여 출력.

    입력: checks: 규칙 결과 dict의 리스트
    반환: 없음
    """
    for check in checks:
        mark = "[NG ]"
        if check["ok"]:
            mark = "[OK ]"
        print(mark, check["name"], check["info"])


def run_broken_spec():
    """일부러 규칙 2개(태그, 포트)를 깨뜨린 설정을 검사(검사기가 제대로 잡는지 확인).

    입력: 없음
    반환: 규칙 결과 dict의 리스트
    """
    broken = setup_load(COMPOSE_PATH)   # 원본을 다시 읽어 고침(원본 dict는 그대로 둠)
    broken["services"]["vllm"]["image"] = "vllm/vllm-openai:latest"   # 규칙 1 위반
    broken["services"]["vllm"]["ports"] = ["8000:8000"]   # 규칙 6 위반(모든 주소에 열림)
    checks = lint(broken)
    print("\n깨뜨린 설정(태그 latest, 포트 8000:8000)의 검사 결과")
    log_checks(checks)
    return checks


def run_live():
    """Docker로 compose를 켜고 엔진이 준비될 때까지 기다린 뒤 모델 이름을 확인.

    입력: 없음
    반환: {"startup_sec", "models"} 또는 Docker가 없을 때 {"skipped": 이유}
    """
    if not ax.command_exists("docker"):
        print("\n[안내] Docker가 없어 --live를 건너뜀 (RunPod Pod, 이 실습 환경에는 Docker가 없음)")
        print("       Docker와 GPU가 있는 Linux 서버에서: docker compose -f deploy/compose.yaml up -d")
        return {"skipped": "docker 없음"}
    ax.run(["docker", "compose", "-f", COMPOSE_PATH, "up", "-d"])
    startup_sec = serving_utils.wait_ready(ENGINE_URL, 900)   # 첫 기동은 최대 15분 기다림
    models = requests.get(ENGINE_URL + "/v1/models", timeout=10).json()
    names = []
    for model in models["data"]:   # /v1/models 응답의 모델 이름
        names.append(model["id"])
    print("엔진 준비", round(startup_sec, 1), "초, 모델", names)
    return {"startup_sec": startup_sec, "models": names}


def save_report(report):
    """results/ex01_container_check.json으로 저장.

    입력: report: 저장할 결과 dict
    반환: 없음
    """
    path = ax.save_json(report, ax.result_path("ex01_container_check.json"))
    print("\n저장:", path)


def debug_check(checks, broken_checks):
    """원본 설정은 8개 모두 통과, 깨뜨린 설정은 2개만 실패해야 함.

    입력
      checks: 원본 설정의 규칙 결과
      broken_checks: 깨뜨린 설정의 규칙 결과
    반환: 없음(어기면 AssertionError)
    """
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert len(checks) == 8, "규칙은 8개"
    assert count_failed(checks) == 0, "deploy/compose.yaml에 규칙 위반 항목 있음"
    assert count_failed(broken_checks) == 2, "깨뜨린 규칙 2개(태그, 포트)만 실패해야 함"
    print("[PASS] ex01")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
