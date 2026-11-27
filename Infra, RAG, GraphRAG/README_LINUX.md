# 수업 5 실습(M6 서빙 인프라, M7 RAG 심화, M8 GraphRAG): Linux(RunPod 개인 Pod) 실행 안내

대상: RunPod 개인 Pod, Ubuntu, 작업 폴더 `/workspace/ax_courses/week5`(글로벌 볼륨, 코드와 결과가 남음). 공용 venv, 모델, llama.cpp 실행 파일은 `/root`(컨테이너 디스크)에 두며 Pod를 끄면 사라짐(7절). 파이썬 파일 실행은 모두 `pyc 파일명`.

순서: 0 풀린 교재 확인 → 1 준비 → 2 모델 사전 다운로드 → 3 환경 점검 → 4 실행 순서 (1~3은 Pod를 켤 때마다)

- Pod 접속과 zip 풀기는 0절의 0-1, 0-2에 있음 (zip과 함께 받은 `00_사전_환경구성_v2.md`의 1절, 2절과 같은 내용)
  - Pod에 접속하기 전에는 이 문서를 열 수 없음 → 그때는 `00_사전_환경구성_v2.md`를 봄
- 걸린 시간과 GPU 메모리 수치는 RTX 5060 Ti 16GB에서 잰 어림값
  - Pod에서는 GPU 종류에 따라 달라짐
- 명령 블록은 한 줄씩 복사해 터미널에 붙여넣고 Enter

기호 풀이

- M6, M7, M8: 모듈 번호
- Pod: RunPod의 개인 GPU 서버
- 글로벌 볼륨(`/workspace`): Pod를 꺼도 남는 디스크
- 컨테이너 디스크(`/root`): Pod를 끄면 지워지는 디스크
- venv: 파이썬 가상환경
- pyc: 공용 venv의 python 단축 명령
- RAG: 문서를 검색해 답에 붙이는 방식
- GraphRAG: 문서에서 만든 지식 그래프로 검색하는 RAG
- GB: 10^9바이트

## 0. 풀린 교재 확인

- 진행 순서는 0-1 Pod 접속 → 0-2 교재 풀기 → 0-3 풀린 교재 확인
  - 0-1은 Pod를 켤 때마다 진행
  - 0-2는 새 zip을 받은 날만 진행
- 0-1, 0-2는 `00_사전_환경구성_v2.md`의 1절, 2절과 같은 내용
- 접속 오류와 새 PC 준비(SSH 키 만들기)는 `00_사전_환경구성_v2.md`의 '접속이 안 될 때', '처음 한 번 (새 PC)' 참고
- `<IP>`처럼 꺾쇠로 감싼 부분은 꺾쇠까지 지우고 본인 값으로 교체

### 0-1. Pod 접속 (Pod를 켤 때마다)

새 Pod는 IP와 PORT가 바뀌고 등록한 공개키도 없음 → 아래 세 단계를 Pod를 켤 때마다 다시 진행

#### IP와 PORT 바꾸기 (내 PC VS Code)

- RunPod 콘솔 → 내 Pod → Connect 탭에서 IP와 PORT 확인
- VS Code 명령 팔레트(Ctrl+Shift+P) → `Remote-SSH: Open SSH Configuration File` → 첫 번째 경로(`~/.ssh/config`) 선택
- `HostName`, `Port` 두 줄만 바꾸고 저장

```text
Host runpod_ax_dev
    HostName <IP>
    Port <PORT>
    User root
    IdentityFile ~/.ssh/id_ed25519
    ServerAliveInterval 60
```

#### 공개키 등록 (Pod 웹 터미널)

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
export PUBLIC_KEY="paste key here"
echo "$PUBLIC_KEY" >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
ssh-keygen -A && service ssh start
```

1. 위 블록을 메모장에 붙여넣기
2. 내 PC Git Bash에서 `cat ~/.ssh/id_ed25519.pub | clip` 실행 (macOS는 `clip` 대신 `pbcopy`)
3. 메모장의 `paste key here` 자리에 붙여넣기 (따옴표는 남김)
4. 메모장 내용 전체를 복사해 Pod 웹 터미널에 붙여넣고 Enter
   - 웹 터미널 위치: RunPod 콘솔 → 내 Pod → Connect → Web Terminal

#### VS Code 접속

- 명령 팔레트 → `Remote-SSH: Connect to Host...` → `runpod_ax_dev` → 지문 확인에서 `Continue` 선택 (OS를 물으면 Linux)
- File → Open Folder → `/workspace` 열기
- Ctrl+`로 터미널 열기 → 0-2부터의 명령은 이 터미널에서 실행

### 0-2. 교재 풀기 (새 zip을 받은 날만)

새 교재 zip(`AX_05_q.zip`)을 VS Code 탐색기의 `/workspace`에 끌어다 놓은 뒤 실행

```bash
cd /workspace
for z in AX_*_q.zip; do python -m zipfile -e "$z" ax_courses && rm "$z"; done   # 올린 교재 zip을 풀고 지움 (이름 수정 불필요)
ls ax_courses   # week5가 보이면 정상
```

- 이미 푼 zip은 다시 올리지 않음 (고친 `_q.py`를 덮어씀)
- 앞 수업 폴더와 `_shared`는 지우지 않음 (준비 스크립트가 씀)
- `No such file or directory: 'AX_*_q.zip'`가 나오면 zip이 `/workspace` 바로 아래에 없음 → 다시 끌어다 놓기

### 0-3. 풀린 교재 확인

```bash
ls /workspace/ax_courses          # week5, _shared가 보이면 정상 (앞 수업 폴더는 있어도 되고 없어도 됨)
ls /workspace/ax_courses/week5    # README_LINUX.md, ex00_env_check.py, ex01~ex10의 _q.py, data, deploy
```
- `week5`가 없으면 0-2를 다시 진행

기호 풀이

- IP, PORT: Pod 접속 주소와 포트 번호
- SSH: 원격 접속 방식
- 공개키(`id_ed25519.pub`): Pod에 등록하는 키
- 개인키(`id_ed25519`): 내 PC에만 두는 키
- 지문: 서버 신원 확인 값
- 명령 팔레트: VS Code의 명령 검색 창
- Git Bash: Windows용 bash 터미널
- `/workspace`: Pod를 꺼도 남는 글로벌 볼륨
- zip: 압축 묶음 파일
- `_q.py`: 빈칸(TODO)을 채우는 실습 파일
- `_shared`: 1절 준비 스크립트가 든 폴더

## 1. 준비 (Pod를 켤 때마다)
```bash
bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh   # 공용 venv, pyc, hf, HF_HOME 구성 + llama.cpp 확인
cat /workspace/setup_status.txt                            # [실패] 줄이 없으면 정상
source ~/.bashrc                                           # 설치 내용을 지금 터미널에 적용(새 터미널은 자동)
apt-get update && apt-get install -y fonts-nanum           # 한글 글꼴 설치(그림의 한글이 네모로 나오지 않게)
cd /workspace/ax_courses/week5
echo $HF_HOME                                              # /root/hf 가 나와야 함
```
- `--no-llama`를 붙이지 않음
  - M6 ex02 `--real`, M7 ex06, M8 ex07~ex10이 llama-server를 씀
- 패키지는 `week5/uv.lock` 기준으로 설치 (수업 4보다 RAG, 게이트웨이 패키지가 늘어남)
- llama.cpp는 아래 순서로 준비됨 (`setup_status.txt`의 `llama` 줄로 확인)
  - 같은 Pod에서 이미 준비했으면 경로만 확인
  - 볼륨에 빌드 사본(`llama.cpp-b11583-build.tar.gz`)이 있으면 `/root/llama.cpp`에 풀기만 함(수십 초), `빌드 사본 풀기`가 보이면 정상
    - 사본을 찾는 곳: `/workspace/ax_courses/_shared/`, `/workspace/ax_courses/`, `/workspace/`
    - 수업 4에서 쓴 사본이나 수업 4 준비 때 저장된 사본이 볼륨에 남아 있으면 이 경우
  - 사본이 없으면 새로 빌드하고 다음 Pod를 위해 사본을 `/workspace/`에 저장
    - `빌드 N분`이 보이면 이 경우 (수십 분 걸림)
    - 빌드 중에는 새 터미널을 열어 2절과 4절 [먼저] 실습을 진행해도 됨
- `[실패]` 줄이 있으면 강사에게 알림
- M8 ex08_lightrag(선택)을 할 때만 lightrag를 더 설치 (4절 M8 아래)
- 한글 글꼴(`fonts-nanum`)은 그림에 한글을 그릴 때 씀
  - 설치하지 않으면 `[안내] 한글 글꼴 없음`이 나오고 그림의 한글이 네모로 나옴 (계산 결과는 같음)
  - ex07 그래프 그림은 노드 이름이 한글이라 글꼴이 있어야 읽을 수 있음

기호 풀이

- hf: Hugging Face 내려받기 명령
- HF_HOME: 모델 캐시 위치를 정하는 환경 변수
- llama.cpp: GGUF 모델을 돌리는 추론 엔진
- llama-server: llama.cpp의 서버 실행 파일
- 빌드 사본: 미리 만들어 둔 llama.cpp 실행 파일 묶음(tar.gz)
- uv.lock: 패키지 버전 잠금 파일

## 2. 모델 사전 다운로드 (Pod를 켤 때마다)
모델은 `/root/hf`(컨테이너 디스크)에 받음. Pod를 끄면 사라지므로 새로 켤 때마다 다시 실행.
```bash
pyc tools_fetch.py   # 모델 3개, 합 7.33GB, 이미 받은 파일은 재사용, 받은 위치와 크기 출력
```
- 받는 모델

  | 모델 | 크기 | 쓰는 실습 |
  |---|---|---|
  | unsloth/Qwen3.5-4B-GGUF의 `Qwen3.5-4B-Q4_K_M.gguf` | 2.74GB | 생성 LLM, M6 ex02, M7 ex06, M8 ex07~ex10 |
  | BAAI/bge-m3 | 2.29GB | 임베딩, M7 ex04~ex06, M8 ex07~ex09 |
  | BAAI/bge-reranker-v2-m3 | 2.29GB | 리랭커, M7 ex05, ex06, M8 ex09 |

- 저장소에서 실습에 필요한 파일만 받음 (그래서 `hf download`보다 `tools_fetch.py`를 씀)
- 선택 옵션: `pyc tools_fetch.py --dry-run`
  - 받지 않고 목록, 크기, 캐시에 있는지만 출력
- 마지막 줄이 `다음: pyc ex00_env_check.py`면 정상
- 받는 동안 새 터미널에서 4절 [먼저] 실습 ex01, ex04 `--self-test`, ex07 `--prebuilt`를 시작해도 됨 (모델 없이 실행)

기호 풀이

- HF: Hugging Face(모델 저장소 사이트)
- 저장소: HF에서 모델 하나를 담은 묶음
- GGUF: llama.cpp 모델 파일 형식
- Q4_K_M: 4bit 양자화 타입
- 4B: 파라미터 40억 개(B = 10억)
- 생성 LLM: 답을 만드는 언어 모델
- 임베딩: 글을 숫자 벡터로 바꾸는 모델
- 리랭커: (질문, 청크) 쌍의 관련도를 다시 매기는 모델
- dry-run: 실제로 하지 않고 할 일만 출력
- 캐시: 받은 파일을 보관해 두고 다시 쓰는 폴더

## 3. 환경 점검
```bash
pyc ex00_env_check.py   # 항목마다 [OK], [안내], [경고], [실패] 한 줄 → 마지막 줄 [PASS] ex00, 요약의 "PASS": true
```
- 점검 항목
  - 파이썬과 패키지, 도우미 모듈 4개
  - GPU
  - llama-server
  - 포트 9560, 9570, 9571, 9572, 9573
  - 실습 데이터(`data/`, `deploy/`)
  - 모델 3개
  - 디스크
  - 형태소 분석기
  - Docker, LightRAG
- `[실패]`: 그 줄의 `→` 뒤 조치를 하고 다시 실행
  - 해결되지 않으면 강사에게 화면을 보여 줌
- `[경고]`, `[안내]`: 통과에 영향 없음
  - `[안내] Docker : 없음`: Pod에는 Docker가 없음(정상) → M6 ex01은 배포 파일 검사만 실행
  - `[안내] LightRAG : 없음`: M8 ex08(선택)만 못 함, 나머지 실습은 그대로 진행
- 실패가 있어도 멈추지 않고 끝까지 점검

기호 풀이

- VRAM: GPU 메모리
- MiB: 2^20바이트
- 포트: 서버가 요청을 받는 번호
- 형태소 분석기: 문장을 낱말 조각으로 나누는 도구(kiwi)
- Docker: 컨테이너를 만들고 실행하는 도구
- LightRAG: 그래프 검색 라이브러리
- `"PASS"`: 실패 항목이 없으면 true

## 4. 실행 순서
`_q.py`의 TODO를 채운 뒤 실행. 채우지 않은 TODO에서는 `NotImplementedError: TODO(n)를 구현할 것`으로 멈춤(정상, n이 채울 번호). 실행은 모두 `/workspace/ax_courses/week5`에서.

M6 서빙 인프라, ex01~ex03
```bash
pyc ex01_container_check_q.py          # [먼저] TODO 1, 2, 3, compose 규칙 8개 검사, GPU와 Docker 없이 1초 안
pyc ex02_fastapi_stream_q.py           # TODO 1, 2, 3, 자가 점검(가짜 업스트림, GPU 없음), 약 15초
pyc ex02_fastapi_stream_q.py --real    # llama-server를 켜고 직접 30회, 게이트웨이 경유 30회를 번갈아 보내 TTFT 중앙값 비교, 1분 이내
pyc ex03_offline_bundle_q.py           # TODO 1, 2, 3, 오프라인 묶음 만들기와 설치 검증, 인터넷 필요, 1분 이내
```
- ex01 `--live`: Docker가 있는 서버에서만 실제로 켬 → Pod에서는 안내만 출력
- ex02 자가 점검에서 TODO가 비어 있으면 서버 쪽 Traceback이 먼저 찍힌 뒤 멈춤 → 마지막 `NotImplementedError` 줄의 TODO 번호를 봄
- ex02 `--real`은 자가 점검이 `[PASS]`가 된 뒤에
- ex02 `--serve`(선택): 게이트웨이만 켜 둠(포트 9570), Ctrl+C로 끔
  - 업스트림 주소는 환경 변수 `UPSTREAMS`(기본 `http://127.0.0.1:9560/v1`), 그 주소의 서버는 직접 켜 둬야 함
- ex02 환경 변수(선택): `MAX_CONCURRENCY`(동시 요청 상한, 기본 32), `QUEUE_WAIT_SEC`(기본 0.5), `TIMEOUT_SEC`(첫 토큰 대기, 기본 10)
- ex03 작업 폴더는 Pod에서 `/root/_offline_tmp`, 끝나면 지워도 됨
  - 볼륨(`/workspace`)에서는 파일 권한을 바꿀 수 없어 휠 받기가 `PermissionError`로 실패함 → 작업 폴더만 컨테이너 디스크에 둠
- 게이트웨이 컨테이너 이미지(`deploy/gateway/Dockerfile`, Docker가 있는 서버에서만)
  - 기본은 `ex02_fastapi_stream_q.py`를 넣음 → TODO 1, 2, 3을 채운 뒤 빌드
  - 넣을 파일은 `deploy/compose.yaml`의 빌드 인자 `GATEWAY_FILE`로 바꿈

M7 RAG 심화, ex04~ex06
```bash
pyc ex04_index_golden_q.py --self-test   # [먼저] TODO 1, 2, GPU 없이 손계산과 대조
pyc ex04_index_golden_q.py               # 골든셋 검증, 청킹 5종 비교, 약 25초
pyc ex05_recall_ladder_q.py --self-test  # TODO 1, 2, GPU 없이 RRF 손계산과 대조
pyc ex05_recall_ladder_q.py              # 검색 사다리 6단 recall 비교, 약 30초
pyc ex06_cited_rag_q.py --self-test      # TODO 1, 2, 3, GPU 없이 작은 예와 대조
pyc ex06_cited_rag_q.py                  # 인용 RAG 평가, llama-server를 켜고 끔, 약 1분
```
- `--self-test`가 대조하는 손계산: M7 덱(`M7_RAG심화와_GraphRAG`)의 장
  - ex04 TODO(2): '지표 예제 표'의 recall@3 (1.0, 0.5, 0 → 평균 0.5)
  - ex05 TODO(2): '지표 예제 표'의 RR (0.5, 1.0, 0 → MRR 0.5)
  - ex05 TODO(1): 'RRF ③ BM25 항 쌓기'
  - ex06 TODO(1): '컨텍스트 조립 코드'
  - ex06 TODO(3): '검색 실패 vs 생성 실패 분리'
- ex05 전체 실행은 TODO(2)에서 먼저 멈춤, `--self-test`는 TODO(1)에서 먼저 멈춤 (두 번호 모두 채우면 됨)
- ex04, ex05의 검색 대상: 기본 문서 80건에 부품 문서와 지침 문서(`data/corpus_m7_extra.jsonl`)를 더한 2,484건
- ex05 결과 보는 곳: 부품 번호 질문(code 열)에서는 BM25(③)와 hybrid(④)가 dense(①)보다 높게 나옴
- ex06 환경 변수(선택): `AX_LLM_PARALLEL=4 pyc ex06_cited_rag_q.py`
  - 빠르지만 답이 실행마다 조금 달라짐

M8 GraphRAG, ex07~ex10
```bash
pyc ex07_kg_build_q.py --prebuilt   # [먼저] TODO 1, 2, 미리 넣은 추출 결과로 병합, 비교, 커뮤니티만, GPU 없음, 약 15초
pyc ex09_multihop_compare_q.py      # TODO 1, 2, 벡터와 그래프 검색 4가지 정답률 비교, 약 3분
pyc ex10_router_q.py                # TODO 1, 2, 질문 유형별 라우팅, ex09 다음에, 1분 이내
# 시간이 남을 때
pyc ex07_kg_build_q.py --docs 8     # 앞 문서 8건만 LLM으로 추출해 전체 단계를 짧게, 약 45초
```
ex08(선택)은 lightrag를 먼저 설치한 뒤 실행
```bash
AXLAB_UV_GROUPS=lightrag bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh --no-llama   # lightrag 설치
pyc ex00_env_check.py               # LightRAG 줄이 [OK]인지 확인
pyc ex08_lightrag_q.py              # LightRAG로 같은 코퍼스 80건 구축과 질의, 약 8분 30초
```
- ex07 q는 TODO(2)에서 먼저 멈춤 (두 번호 모두 채우면 됨)
- ex07 인자 없이 실행하면 문서 80건 전체 구축(약 2분 30초, LLM 호출 91회)
- ex09가 읽는 그래프
  - `results/ex07_graph.json`이 문서 80건으로 만든 것이면 그 파일
  - 아니면 `data/kg_prebuilt.json`(미리 만든 그래프)
  - 그래서 ex07 `--docs 8`을 먼저 돌려도 ex09 결과는 같음
- ex10은 `results/ex09_multihop.json`을 다시 씀 → 반드시 ex09 다음에
- ex10 결과 보는 곳: rule 라우터와 oracle의 정답률이 한 경로만 쓰는 정책보다 높고, 질문당 호출 수는 '항상 global'보다 적음
  - 전역 질문만 global 경로로 보내기 때문 (전역 질문은 global 경로의 정답률이 가장 높음)
- ex08 lightrag 설치는 Pod를 켤 때마다 한 번, ex08을 실행하기 전에
  - 1절 준비 뒤라면 다른 실습을 먼저 돌린 다음에 설치해도 됨
  - 공용 venv에 패키지를 더하므로 다른 실습이 끝난 뒤에 실행
  - 설치하지 않고 ex08을 실행하면 `No module named 'lightrag'`로 멈춤
  - ex08은 처음 실행할 때 인터넷에서 인코딩 파일을 받음
  - 작업 폴더는 Pod에서 `/root/_lightrag_work`, 실행마다 다시 만듦
    - 볼륨(`/workspace`)에서는 파일 이름을 바꿀 수 없어 LightRAG의 저장이 실패함 → 작업 폴더만 컨테이너 디스크에 둠
  - 1절 준비 스크립트를 그룹 없이 다시 실행하면 lightrag가 빠짐 → 위 명령을 다시 실행

| 순서 | 파일, 옵션 | 실습 이름 | 구분 | 산출물(results/) |
|---|---|---|---|---|
| 0 | ex00_env_check.py | 환경 점검 | 준비 | (화면 출력) |
| 1 | ex01_container_check_q.py | M6 실습 1 컨테이너 배포 파일 검사 | 먼저 | ex01_container_check.json |
| 2 | ex02_fastapi_stream_q.py | M6 실습 2 게이트웨이 자가 점검(폴백, 429, 503) | 이어서 | ex02_selftest.json |
| 3 | ex02_fastapi_stream_q.py `--real` | M6 실습 2 게이트웨이 오버헤드 측정 | 이어서 | ex02_real.json |
| 4 | ex03_offline_bundle_q.py | M6 실습 3 오프라인 반입과 설치 검증 | 이어서 | ex03_offline_bundle.json |
| 5 | ex04_index_golden_q.py `--self-test` | M7 실습 1 지표 손계산 대조 | 먼저 | (화면 출력) |
| 6 | ex04_index_golden_q.py | M7 실습 1 골든셋 검증과 청킹 비교 | 이어서 | ex04_golden_check.json, ex04_chunking.json |
| 7 | ex05_recall_ladder_q.py | M7 실습 2 검색 사다리 | 이어서 | ex05_recall_ladder.json, .png |
| 8 | ex06_cited_rag_q.py | M7 실습 3 출처 인용 RAG | 이어서 | ex06_cited_rag.json |
| 9 | ex07_kg_build_q.py `--prebuilt` | M8 실습 1 지식 그래프 병합과 커뮤니티 | 먼저 | ex07_kg_metrics.json, ex07_graph.png |
| 10 | ex09_multihop_compare_q.py | M8 실습 2 다중 홉 질문 비교 | 이어서 | ex09_multihop.json, .png |
| 11 | ex10_router_q.py | M8 실습 3 질문 유형별 라우팅 | 이어서 | ex10_router.json |
| 12 | ex07_kg_build_q.py `--docs 8` | M8 실습 1 LLM 추출부터 구축 | 이어서 | ex07_kg_metrics.json, ex07_graph.json, ex07_graph.png |
| 13 | ex08_lightrag_q.py | M8 실습 1 선택 LightRAG | 이어서 | ex08_lightrag.json |

- 먼저: 전원이 끝내는 실습 (모듈마다 1개, GPU 없이 실행)
- 이어서: 그 뒤에 진행하는 실습 (12, 13은 시간이 남을 때)
- 인터넷이 필요한 실습: 4, 13
- llama-server를 켜는 실습: 3, 8, 10, 11, 12, 13 (실습이 켜고 끔)
- 서버 로그: `results/logs/`(ex02_llm.log, ex06_llm.log 등)
- 실행이 끝나면 마지막 줄 `[PASS] exNN` 확인

기호 풀이

- TODO: 직접 채울 코드 자리
- NotImplementedError: 아직 채우지 않은 TODO를 알리는 파이썬 오류
- compose: 컨테이너 여러 개를 한 파일(YAML)로 정의하는 Docker 도구
- 게이트웨이: 클라이언트와 엔진 사이에서 요청을 받아 넘기는 서비스
- 업스트림: 게이트웨이가 요청을 넘기는 뒤쪽 서버
- 폴백: 앞 업스트림이 실패하면 다음 업스트림으로 넘어가는 것
- 429: 지금 바빠 받을 수 없다는 HTTP 상태 코드
- 503: 넘길 업스트림이 모두 실패했다는 HTTP 상태 코드
- TTFT: 첫 토큰이 올 때까지의 시간
- 오버헤드: 게이트웨이를 거쳐 늘어난 시간
- 오프라인 묶음: 인터넷이 막힌 곳에 가져갈 패키지 파일과 해시 목록
- 골든셋: 질문, 정답 문서, 정답 문자열을 적어 둔 평가 문항 묶음
- 청킹: 문서를 검색 단위(청크)로 자르기
- dense: 임베딩 벡터로 찾는 검색
- BM25: 단어 일치로 찾는 키워드 검색
- RRF: 순위만으로 여러 검색 결과를 합치는 방법
- hybrid: dense와 BM25를 RRF로 합친 검색
- recall@k: 상위 k 안의 정답 문서 수 ÷ 정답 문서 수
- RR: 1 ÷ 첫 정답 문서 순위
- 커뮤니티: 간선이 촘촘한 노드 묶음
- 다중 홉: 문서 여러 개를 이어야 답이 나오는 질문
- 라우팅: 질문을 보고 검색 경로를 고르는 일
- json, png: 결과, 그림 파일
- `[PASS]`: 실습의 자체 검사 통과 표시

## 5. 포트와 GPU 메모리 참고

| 포트 | 서버 | 쓰는 실습 | 켜고 끄기 |
|---|---|---|---|
| 9560 | llama-server(생성 LLM) | M6 ex02 `--real`, M7 ex06, M8 ex07~ex10 | 실습이 켜고 끔 |
| 9570 | 게이트웨이 | M6 ex02 | 실습이 켜고 끔 (`--serve`는 Ctrl+C) |
| 9571, 9572, 9573 | 시험용 가짜 업스트림 | M6 ex02 자가 점검 | 실습이 켜고 끔 |

- 실습 포트는 모두 9500~9600 범위
- 8000, 8001, 8081, 8501, 8888은 Pod가 쓰는 포트라 쓰지 않음
  - `deploy/compose.yaml` 안의 8000, 8090은 컨테이너 안 설정이라 Pod에서 열리지 않음
- llama-server는 한 번에 하나만 → 실습 하나가 끝난 뒤 다음 실습 실행
- GPU 메모리 최대 사용량 (RTX 5060 Ti 16GB에서 잰 값, 화면 표시가 쓰는 1~2GB 포함)
  - ex02 `--real`: 3,840 MiB
  - ex04: 2,053 MiB
  - ex05: 3,119 MiB
  - ex06: 6,341 MiB
  - ex09: 6,417 MiB
  - ex10: 3,844 MiB
  - ex07 80건 전체: 5,175 MiB
  - ex08 80건 전체: 5,161 MiB
- 환경 점검은 GPU 메모리 12,000 MiB 이상을 기준으로 봄

기호 풀이

- 9560 등: 포트 번호
- MiB: 2^20바이트

## 6. 막혔을 때
- 서버가 남았을 때 (중간에 멈춤, `포트 9560를 이미 쓰는 중` 오류, ex00의 GPU 사용 중 경고)
  ```bash
  pkill -f llama-server       # 남은 llama-server 종료
  nvidia-smi                  # GPU 메모리가 비었는지 확인
  ```
  - 게이트웨이 포트(9570~9573)가 남았으면 `pkill -f ex02_fastapi_stream`
  - 어떤 프로그램이 포트를 쓰는지: `ss -ltnp | grep :9560`(번호만 바꿈)
  - llama-server나 실습 파이썬이 아닌 프로그램(nginx 등 Pod 기본 프로그램)이 쓰는 중이면 끄지 말고 강사에게 알림
- `llama-server를 찾지 못함`(ex00 또는 실습)
  - `cat /workspace/setup_status.txt`의 `llama` 줄 확인
  - `[실패]`가 있거나 1절을 `--no-llama`로만 돌렸으면 1절 명령을 다시 실행 → `source ~/.bashrc`
  - 빌드 중(`[진행 중] llama.cpp 빌드 중`)이면 끝날 때까지 GPU 없는 [먼저] 실습 진행
- ex03이 uv를 찾지 못하거나 패키지를 받지 못할 때
  - `which uv`로 uv 위치 확인 → 나온 경로로 `UV=<uv 경로> pyc ex03_offline_bundle_q.py`
  - 인터넷이 필요한 실습 → 네트워크 오류면 잠시 뒤 다시 실행
  - 그래도 안 되면 화면 전체를 강사에게 보여 줌
- ex08이 `No module named 'lightrag'`로 멈출 때: 4절 M8 아래 lightrag 설치 명령 실행
- 모델을 못 찾을 때(`HF 캐시에 없음`): `pyc tools_fetch.py` 다시 실행(받은 부분은 이어서 받음)
- 디스크 부족(`No space left`, tools_fetch의 `[건너뜀]`)
  - 확인 `df -h /root`
  - 강사에게 알림(Container Disk 확장)
- `pyc`, `hf`: command not found → 1절 준비 스크립트 실행 후 `source ~/.bashrc`
- 1절 준비 스크립트가 `uv.lock 없음`으로 멈출 때
  - 이유: 볼륨의 `_shared/pod_setup_uv_linux.sh`가 `week5/uv.lock`을 찾지 않는 옛 파일
  - 조치: 0-2대로 이번 zip을 다시 풀어 `_shared/pod_setup_uv_linux.sh`를 덮어쓴 뒤 1절부터 다시
  - 확인: 아래 명령이 1 이상을 출력하면 새 파일
  ```bash
  grep -c week5 /workspace/ax_courses/_shared/pod_setup_uv_linux.sh
  ```
- `data/... 없음`(ex00 데이터 줄): 교재가 덜 풀림 → 0절 확인
- 해결되지 않으면 화면 전체를 강사에게 보여 줌

기호 풀이

- pkill -f: 이름이 들어간 프로세스를 종료하는 명령
- ss -ltnp: 열려 있는 포트와 프로그램을 보여 주는 명령
- nvidia-smi: GPU 상태 확인 명령
- nginx: 웹 서버 프로그램
- df -h: 디스크 여유를 보여 주는 명령
- which: 명령의 실행 파일 위치를 알려 주는 명령
- uv: 파이썬 패키지 설치 도구

## 7. 수업 종료
- 끄기 전: `nvidia-smi`로 남은 서버 확인, 남았으면 `pkill -f llama-server`
- 남는 것(글로벌 볼륨)
  - `/workspace/ax_courses/week5`의 코드와 `results/`
  - llama.cpp 빌드 사본(1절에서 새로 빌드했다면 `/workspace/`에 저장됨)
- 사라지는 것(컨테이너 디스크)
  - 공용 venv, `pyc`, `hf`, lightrag
  - 모델(`/root/hf`)
  - `/root/llama.cpp`
  - 다음에 Pod를 켜면 0-1(접속)과 1, 2절부터 다시 실행
- 교재 zip은 다시 풀지 않음(고친 `_q.py`를 덮어씀)
- 내 PC로 받기: VS Code 탐색기에서 파일 우클릭 → Download
