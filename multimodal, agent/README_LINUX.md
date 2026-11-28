# 수업 6 실습(M9 멀티모달, M10 에이전트 하네스 I, M11 에이전트 하네스 II): Linux(RunPod 개인 Pod) 실행 안내

대상: RunPod 개인 Pod, Ubuntu, 작업 폴더 `/workspace/ax_courses/week6`(글로벌 볼륨, 코드와 결과가 남음). 공용 venv, 모델, llama.cpp 실행 파일은 `/root`(컨테이너 디스크)에 두며 Pod를 끄면 사라짐(9절). 파이썬 파일 실행은 모두 `pyc 파일명`.

순서: 0 풀린 교재 확인 → 1 준비 → 2 모델 사전 다운로드 → 3 환경 점검 → 4 실행 순서 (1~3은 Pod를 켤 때마다)

- Pod 접속과 zip 풀기는 0절의 0-1, 0-2에 있음 (zip과 함께 받은 `00_사전_환경구성_v2.md`의 1절, 2절과 같은 내용)
  - Pod에 접속하기 전에는 이 문서를 열 수 없음 → 그때는 `00_사전_환경구성_v2.md`를 봄
- 걸린 시간과 GPU 메모리 수치는 GPU 메모리 16GB인 PC에서 잰 어림값
  - Pod에서는 GPU 종류에 따라 달라짐
- 명령 블록은 한 줄씩 복사해 터미널에 붙여넣고 Enter
- 모델 하나(llama-server, 포트 9580)가 세 모듈의 글, 이미지, 도구 호출을 모두 처리

기호 풀이

- M9, M10, M11: 모듈 번호
- Pod: RunPod의 개인 GPU 서버
- 글로벌 볼륨(`/workspace`): Pod를 꺼도 남는 디스크
- 컨테이너 디스크(`/root`): Pod를 끄면 지워지는 디스크
- venv: 파이썬 가상환경
- pyc: 공용 venv의 python 단축 명령
- 멀티모달: 글과 이미지를 함께 다루는 모델
- 에이전트: 도구를 부르며 스스로 다음 단계를 정하는 프로그램
- 하네스: 에이전트를 돌리고 기록하고 평가하는 틀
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

새 교재 zip(`AX_06_q.zip`)을 VS Code 탐색기의 `/workspace`에 끌어다 놓은 뒤 실행

```bash
cd /workspace
for z in AX_*_q.zip; do python -m zipfile -e "$z" ax_courses && rm "$z"; done   # 올린 교재 zip을 풀고 지움 (이름 수정 불필요)
ls ax_courses   # week6이 보이면 정상
```

- 이미 푼 zip은 다시 올리지 않음 (고친 `_q.py`를 덮어씀)
- 앞 수업 폴더와 `_shared`는 지우지 않음 (준비 스크립트가 씀)
- `No such file or directory: 'AX_*_q.zip'`가 나오면 zip이 `/workspace` 바로 아래에 없음 → 다시 끌어다 놓기

### 0-3. 풀린 교재 확인

```bash
ls /workspace/ax_courses          # week6, _shared가 보이면 정상 (앞 수업 폴더는 있어도 되고 없어도 됨)
ls /workspace/ax_courses/week6    # README_LINUX.md, ex00_env_check.py, ex01~ex10의 _q.py, ex06_mcp_server_q.py, TOOLS.md, data
```
- `week6`이 없으면 0-2를 다시 진행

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
cd /workspace/ax_courses/week6
echo $HF_HOME                                              # /root/hf 가 나와야 함
```
- `--no-llama`를 붙이지 않음
  - 이번 실습은 거의 모두 llama-server를 씀
- 패키지는 `week6/uv.lock` 기준으로 설치 (수업 5보다 이미지, PDF, OCR, MCP 패키지가 늘어남)
- llama.cpp는 아래 순서로 준비됨 (`setup_status.txt`의 `llama` 줄로 확인)
  - 같은 Pod에서 이미 준비했으면 경로만 확인
  - 볼륨에 빌드 사본(`llama.cpp-b11583-build.tar.gz`)이 있으면 `/root/llama.cpp`에 풀기만 함(수십 초), `빌드 사본 풀기`가 보이면 정상
    - 사본을 찾는 곳: `/workspace/ax_courses/_shared/`, `/workspace/ax_courses/`, `/workspace/`
    - 앞 수업에서 쓴 사본이 볼륨에 남아 있으면 이 경우
  - 사본이 없으면 새로 빌드하고 다음 Pod를 위해 사본을 `/workspace/`에 저장
    - 빌드를 시작하면 `=== llama.cpp b11583 CUDA 빌드` 줄이 나오고, 끝나면 `빌드 N분`이 보임 (수십 분 걸림)
    - 빌드 중에는 새 터미널을 열어 `cd /workspace/ax_courses/week6` 뒤 2절과 4절의 `--self-test` 실행을 진행해도 됨
    - 새 터미널에 `[axlab] 환경 설치 중` 줄이 나와도 그대로 진행 (venv는 빌드 전에 이미 준비됨)
- `[실패]` 줄이 있으면 강사에게 알림
- 한글 글꼴(`fonts-nanum`)은 그림에 한글을 그릴 때 씀
  - 설치하지 않으면 `[안내] 한글 글꼴 없음`이 나오고 그림의 한글이 네모로 나옴 (계산 결과는 같음)

기호 풀이

- hf: Hugging Face 내려받기 명령
- HF_HOME: 모델 캐시 위치를 정하는 환경 변수
- llama.cpp: GGUF 모델을 돌리는 추론 엔진
- llama-server: llama.cpp의 서버 실행 파일
- 빌드 사본: 미리 만들어 둔 llama.cpp 실행 파일 묶음(tar.gz)
- uv.lock: 패키지 버전 잠금 파일
- OCR: 이미지 속 글자를 읽어 글로 바꾸는 기술
- MCP: 모델이 쓸 도구를 서버가 알려 주고 불러 주는 통신 규약

## 2. 모델 사전 다운로드 (Pod를 켤 때마다)
모델은 `/root/hf`(컨테이너 디스크)에 받음. Pod를 끄면 사라지므로 새로 켤 때마다 다시 실행.
```bash
cd /workspace/ax_courses/week6   # 실습 폴더로 이동 (새 터미널에서도 필요)
pyc tools_fetch.py   # 파일 2개, 합 3.41GB, 이미 받은 파일은 재사용, 받은 위치와 크기 출력
```
- 받는 파일 (저장소 unsloth/Qwen3.5-4B-GGUF)

  | 파일 | 크기 | 쓰임 |
  |---|---|---|
  | `Qwen3.5-4B-Q4_K_M.gguf` | 2.74GB | 모델 본체, 글과 도구 호출 |
  | `mmproj-F16.gguf` | 0.67GB | 이미지 입력용 파일 |

- 저장소에서 실습에 필요한 파일만 받음 (그래서 `hf download`보다 `tools_fetch.py`를 씀)
- OCR 모델은 패키지에 들어 있어 따로 받지 않음
- 선택 옵션: `pyc tools_fetch.py --dry-run`
  - 받지 않고 목록, 크기, 캐시에 있는지만 출력
- 마지막 줄이 `다음: pyc ex00_env_check.py`면 정상
- 받는 동안 새 터미널에서 `cd /workspace/ax_courses/week6` 뒤 4절의 `--self-test` 실행(GPU와 모델 없이 실행)을 시작해도 됨

기호 풀이

- HF: Hugging Face(모델 저장소 사이트)
- 저장소: HF에서 모델 하나를 담은 묶음
- GGUF: llama.cpp 모델 파일 형식
- Q4_K_M: 4bit 양자화 타입
- 4B: 파라미터 40억 개(B = 10억)
- mmproj: 이미지를 모델이 읽는 벡터로 바꾸는 부분을 담은 파일
- F16: 16bit 실수
- dry-run: 실제로 하지 않고 할 일만 출력
- 캐시: 받은 파일을 보관해 두고 다시 쓰는 폴더

## 3. 환경 점검
```bash
pyc ex00_env_check.py   # 항목마다 [OK], [안내], [경고], [실패] 한 줄 → 마지막 줄 [PASS] ex00, 요약의 "PASS": true
```
- 점검 항목
  - 파이썬과 패키지, 도우미 모듈 6개
  - GPU
  - llama-server
  - 포트 9580, 9590
  - 실습 데이터(`data/` 13개)
  - 모델 파일 2개
  - 디스크
  - OCR(보고서 2쪽을 읽어 봄)
  - MCP(시험용 서버를 띄워 도구 하나를 불러 봄)
  - Langfuse(`week6/.env`의 키로 Langfuse Cloud에 접속해 봄)
    - 키가 없으면 `[안내]`, 접속이 안 되면 `[경고]` (통과에 영향 없음, M11 ex08 전에 5절대로 준비)
  - LLM 서버(켜기 → 이미지 질문 1건 → 도구 호출 1건 → 끄기)
- LLM 서버 줄은 앞 항목에 `[실패]`가 없을 때만 점검
  - 서버를 켜므로 1분 안팎 걸릴 수 있음
  - `[안내] LLM 서버 : 앞 항목에 [실패]가 있어 점검 생략`이면 앞 실패부터 해결
- `[실패]`: 그 줄의 `→` 뒤 조치를 하고 다시 실행
  - 해결되지 않으면 강사에게 화면을 보여 줌
- `[경고]`, `[안내]`: 통과에 영향 없음
- 실패가 있어도 멈추지 않고 끝까지 점검

기호 풀이

- LLM: 대규모 언어 모델
- VRAM: GPU 메모리
- MiB: 2^20바이트
- 포트: 서버가 요청을 받는 번호
- 도구 호출: 모델이 도구 이름과 인자를 골라 실행을 요청하는 것
- `"PASS"`: 실패 항목이 없으면 true

## 4. 실행 순서
`_q.py`의 TODO를 채운 뒤 실행. 채우지 않은 TODO에서는 `NotImplementedError: TODO(n)를 구현할 것`으로 멈춤(정상, n이 채울 번호). TODO를 채우면 그 자리의 `raise NotImplementedError` 줄은 지움. 실행은 모두 `/workspace/ax_courses/week6`에서 함.

- 멈추는 TODO는 번호 순서가 아니라 불리는 순서를 따름 → 화면에 나온 번호부터 채움
- ex08은 TODO가 없는 완성 코드 (실행 결과를 Langfuse 화면에서 읽는 실습, 5절 준비가 먼저)
- `--self-test`, `--dry-run`, `--no-llm`, `--check`는 GPU 없이 짧게 끝남 → 파일마다 이것부터 실행
- 실습 파일은 llama-server를 스스로 켜고 끝에 끔 (따로 켜지 않음)

M9 멀티모달, ex01~ex03
```bash
pyc ex01_vlm_image_qa_q.py --self-test   # [먼저] TODO 1, 2, GPU 없이 이미지 토큰 손계산과 대조
pyc ex01_vlm_image_qa_q.py               # 이미지 질문 16문항, 긴 변 5가지 비교, 약 13초
pyc ex02_ocr_vs_vlm_q.py --self-test     # TODO 1, 2, 3, GPU 없이 손계산과 대조
pyc ex02_ocr_vs_vlm_q.py                 # 20문항 글자층, OCR, VLM 경로 비교와 양식 4장 추출, 약 27초
pyc ex03_mm_search_qa_q.py --self-test   # TODO 1, 2, 3, GPU 없이 MaxSim 손계산과 대조
pyc ex03_mm_search_qa_q.py               # 쪽 검색 + VLM 답 생성(20문항), 약 22초
```
- ex02 q는 모든 모드에서 TODO(1)이 먼저 멈춤 (기본 실행은 ex03이 읽는 `results/ex02_page_texts.json`을 저장한 뒤 멈춤)
- ex03은 ex02가 남긴 `results/ex02_page_texts.json`을 읽음, 없으면 안내를 찍고 멈춤 → ex02를 먼저 실행
- ex03 `--no-summary`(선택): VLM 요약 없이 색인해 요약 효과 비교

M10 에이전트 하네스 I, ex04~ex07
```bash
pyc ex04_agent_loop_q.py --self-test        # [먼저] TODO 1, 2, 3, 가짜 모델 답으로 루프 확인, GPU 없음, 약 3초
pyc ex04_agent_loop_q.py                    # 실행 4건으로 루프 확인, 약 10초
pyc ex05_budget_ablation_q.py --self-test   # TODO 1, 2, 3, GPU 없음
pyc ex05_budget_ablation_q.py               # 예산 설정 3가지 × 과업 3가지, 약 30초
# ex06_mcp_server_q.py의 TODO 1(register_search_docs)을 먼저 채움 (서버는 따로 실행하지 않음)
pyc ex06_mcp_client_q.py --no-llm           # TODO 1, 2, MCP 서버 발견과 세션 수명, GPU 없음, 약 21초
pyc ex06_mcp_client_q.py                    # 직접 도구와 MCP 경유 도구 비교(20문항), 약 48초
# 시간이 남을 때 (선택)
pyc ex07_agent_vs_vlm_q.py --self-test      # TODO 1, 2, GPU 없음
pyc ex07_agent_vs_vlm_q.py                  # 전부 VLM과 에이전트 비교(20문항), 약 49초
```
- M10 실습은 M9 결과와 무관 (검색 색인을 직접 만듦) → M9를 끝내지 못해도 그대로 진행
- ex04, ex05 q는 모든 모드에서 TODO(1)이 먼저 멈춤 (기본 실행도 서버를 켜기 전에 자가 점검부터 돌림)
- ex04 기본 실행은 질문 3종(chain_2tools, one_tool, no_tool)과 오류 주입(inject_k20)의 4건을 차례로 돌림
- ex06, ex07은 서버 파일 `ex06_mcp_server_q.py`를 띄움 (sol은 `ex06_mcp_server_sol.py`)
  - 서버 TODO(1)이 비어 있으면 마지막 줄에 `MCP 서버 연결 실패: … → ex06_mcp_server_q.py의 TODO를 먼저 채운 뒤 다시 실행`이 나옴
  - 서버를 채우면 ex06은 클라이언트 TODO(1), ex07은 ex07 TODO(1)에서 멈춤
- ex05 `--hard-cap 8`(선택): 반복 상한을 줄여 빠르게 확인
- 서버 `ex06_mcp_server_q.py`는 따로 띄우지 않음 (클라이언트가 직접 띄우고 끔)
  - 혼자 실행하면(`pyc ex06_mcp_server_q.py`) 입력을 기다리며 멈춘 것처럼 보임 → Ctrl+C로 끔
  - `--http`(선택): 포트 9590으로 띄움, Ctrl+C로 끔
- 도구 설명과 오류 코드: `TOOLS.md`

M11 에이전트 하네스 II, ex08~ex10
```bash
pyc ex08_tracing_q.py --check         # [먼저] TODO 없음, 5절 준비 뒤 GPU 없이 Langfuse 연결 확인
pyc ex08_tracing_q.py                 # 과업 20건을 1번씩, 트레이스를 Langfuse Cloud로 보냄
pyc ex08_tracing_q.py --seed 8        # 같은 실행을 seed 8로 (선택)
pyc ex09_eval_harness_q.py --self-test   # TODO 1, 2, GPU 없이 pass 지표 손계산과 대조
pyc ex09_eval_harness_q.py            # 과업 20건 × 3번, pass@1, pass@k, pass^k, 약 76초
pyc ex10_regression_q.py --dry-run    # TODO 1, 2, GPU 없이 판정 규칙 확인
pyc ex10_regression_q.py              # 도구 설명 변경 전후 비교, ex09 다음에, 약 78초
pyc ex10_regression_q.py --change system   # 시스템 프롬프트 변경 전후 비교, 약 78초
```
- ex08
  - 키가 없거나 틀리면 안내를 출력하고 서버를 켜지 않은 채 끝남 → 5절 확인
  - 과업 1회가 Langfuse 트레이스 1개 (이름 `ex08 T01` 꼴), 한 번 돌린 20건이 세션 1개
  - 트레이스 안에는 `run_agent`(agent) 아래 `chat`(generation, LLM 호출)과 도구 이름(tool)이 단계마다 붙음
  - 트레이스마다 점수 `pass`, `traj_ok`(1 또는 0), `failure`(실패 패턴 이름)
  - 화면 끝 `[요약]`의 `session_id`로 세션을 찾고, `trace_urls`에서 실패한 과업의 트레이스 주소를 엶
  - 결과표 `ex08_runs_seed7.csv`의 마지막 열 `trace_id`가 Langfuse 트레이스 id
  - Langfuse 화면에 보이기까지 조금 걸릴 수 있음 → 잠시 뒤 새로고침
  - 걸린 시간은 이전 판(Langfuse 전송 없음)에서 약 31초
- ex09, ex10 q는 TODO(1)에서 먼저 멈춤 (서버를 켜는 실행은 LLM 실행이 끝난 뒤 멈춤)
- ex09 `--k`, `--tag`(선택): 반복 수(기본 3), 결과 파일 이름표(기본 baseline)
- ex10은 ex09의 `results/ex09_rows_baseline.csv`를 기준선으로 씀
  - 없으면 안내를 출력하고 끝남 (ex09를 먼저 실행)
- ex10이 차단으로 판정하면 `[PASS]` 뒤 종료 코드 1로 끝남 (정상, 자동화에서 병합을 막는 신호)
- M11 실습은 temperature 0.7에 seed를 고정해 돌림
  - 걸린 시간은 실행마다 조금 다름
  - GPU 종류가 다르면 같은 seed에서도 답과 성공률이 달라질 수 있음
- ex09의 pass@1, pass@k, pass^k는 서로 다른 값으로 나올 수 있음 (pass@k ≥ pass@1 ≥ pass^k)
- 변경 전후 평균 차이가 작아도 한 과업이 크게 뒤집힐 수 있음 → ex10 화면의 big_flips와 `ex10_traces/` 확인
- `ex10_traces/`는 big_flips 과업이 있을 때만 생김 (없으면 폴더가 없어도 정상)
  - 과업마다 기준선과 변경 후 궤적 2개씩 (예: `T20_baseline_rep0.jsonl`)

| 순서 | 파일, 옵션 | 실습 이름 | 구분 | 산출물(results/) |
|---|---|---|---|---|
| 0 | ex00_env_check.py | 환경 점검 | 준비 | (화면 출력) |
| 1 | ex01_vlm_image_qa_q.py `--self-test`, 기본 | M9 실습 1 이미지 질문과 해상도 | 먼저 | ex01_image_qa.json |
| 2 | ex02_ocr_vs_vlm_q.py | M9 실습 2 OCR과 VLM 비교 | 이어서 | ex02_compare.json, ex02_form_fields.json, ex02_page_texts.json |
| 3 | ex03_mm_search_qa_q.py | M9 실습 3 문서 검색과 답 생성 | 이어서 | ex03_search_qa.json, ex03_page_index.json |
| 4 | ex04_agent_loop_q.py `--self-test`, 기본 | M10 실습 1 에이전트 루프 | 먼저 | ex04_runs.jsonl |
| 5 | ex05_budget_ablation_q.py | M10 실습 2 예산과 맴돌기 비교 | 이어서 | ex05_ablation.csv, .png, ex05_ablation_iters.json |
| 6 | ex06_mcp_server_q.py TODO 1 → ex06_mcp_client_q.py `--no-llm`, 기본 | M10 실습 3 MCP 서버와 클라이언트 | 이어서 | ex06_mcp_compare.json |
| 7 | ex07_agent_vs_vlm_q.py | M10 선택 실습 에이전트와 VLM | 이어서 | ex07_agent_vs_vlm.json |
| 8 | ex08_tracing_q.py `--check`, 기본 | M11 실습 1 추적과 궤적(Langfuse) | 먼저 | ex08_runs_seed7.csv, ex08_failures_seed7.json, Langfuse 트레이스 20개 |
| 9 | ex09_eval_harness_q.py | M11 실습 2 반복 평가 | 이어서 | ex09_rows_baseline.csv, ex09_summary_baseline.json |
| 10 | ex10_regression_q.py `--dry-run`, 기본 | M11 실습 3 회귀 판정 | 이어서 | ex09_rows_changed.csv, ex10_verdict.json, ex10_traces/ |

- 먼저: 전원이 끝내는 실습 (모듈마다 1개)
- 이어서: 그 뒤에 진행하는 실습 (7은 시간이 남을 때)
- `--self-test`, `--dry-run`, `--no-llm`, `--check` 외의 실행은 llama-server를 켜고 끔
- ex10은 실행마다 changed 결과와 `ex10_verdict.json`을 덮어씀
- 서버 로그: `results/logs/`(ex01_llm.log 등)
- 실행이 끝나면 마지막 줄 `[PASS] exNN` 확인

기호 풀이

- TODO: 직접 채울 코드 자리 (ex08은 없음)
- NotImplementedError: 아직 채우지 않은 TODO를 알리는 파이썬 오류
- VLM: 이미지를 읽고 답하는 언어 모델
- 이미지 토큰: 이미지를 모델 입력으로 바꾼 조각
- 글자층: PDF 안에 글로 들어 있는 부분
- recall: 찾아야 할 쪽을 상위 안에 찾은 비율
- MaxSim: 질문 조각마다 가장 비슷한 쪽 조각 점수를 골라 더하는 방법
- 예산: 반복 수, 토큰, 비용, 시간의 상한
- 맴돌기: 같은 도구를 같은 인자로 되풀이하는 것
- 세션: 클라이언트와 MCP 서버의 연결 하나
- 궤적(trace): 실행 한 번의 단계별 기록
- span: 궤적 안의 단계 하나(LLM 호출, 도구 호출)
- Langfuse 트레이스: Langfuse Cloud에 보낸 실행 한 번의 기록 (5절)
- 과업(task): 평가 문항 하나
- temperature: 답의 무작위 정도
- 기준선(baseline): 바꾸기 전 설정의 결과표
- big_flips: 변경 전후 성공률 차이의 크기가 0.5 이상인 과업
- 종료 코드: 프로그램이 끝날 때 돌려주는 번호(0이 정상 끝)
- json, jsonl, csv, png: 결과, 한 줄에 하나씩 쓴 결과, 표, 그림 파일
- `[PASS]`: 실습의 자체 검사 통과 표시

## 5. Langfuse Cloud 준비 (M11 ex08)

ex08은 에이전트 실행 기록을 Langfuse Cloud(트레이스를 받아 저장하고 웹 화면으로 보여 주는 관측 서비스)로 보냄. 키는 한 번만 만들면 되고, `week6/.env`는 볼륨에 남아 Pod를 다시 켜도 그대로 씀.

1. 가입 (내 PC 브라우저)
   - https://cloud.langfuse.com/auth/sign-up (EU 지역, 기본)
   - 다른 지역을 쓰려면 그 지역 주소에서 가입: US https://us.cloud.langfuse.com, Japan https://jp.cloud.langfuse.com
   - 지역마다 계정과 데이터가 따로 → 4의 주소는 가입한 지역 주소
   - 무료 Hobby 요금제로 충분함 (신용카드 필요 없음, 월 50k units, 지난 30일 데이터 조회, 사용자 2명)
2. 가입 뒤 화면 안내대로 조직(organization)과 프로젝트를 만듦 (이름 자유, 예: `ax-week6`)
3. 프로젝트 설정에서 API 키를 새로 만듦 → 공개 키(`pk-lf-…`)와 비밀 키(`sk-lf-…`)를 복사
4. `.env` 작성 (Pod 터미널)
   ```bash
   cd /workspace/ax_courses/week6
   cp .env.example .env
   ```
   - VS Code 탐색기에서 `week6/.env`를 열어 세 줄의 값을 바꾸고 저장
   ```text
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_BASE_URL=https://cloud.langfuse.com
   ```
   - ⚠️ 비밀 키는 채팅, 메신저, 화면 공유에 올리지 않음 (AI 도구에 `.env` 내용을 보여 달라고 하지도 않음)
5. 확인
   ```bash
   pyc ex08_tracing_q.py --check   # 마지막 줄 [PASS] ex08 (check), 시험 트레이스 주소 출력
   ```
   - 출력된 주소를 내 PC 브라우저에서 열어 `ex08 연결 확인` 트레이스가 보이면 준비가 끝남
- Langfuse로 보내는 것: 과업 질문, LLM에 넣은 메시지와 모델 답, 도구 인자와 결과, 토큰 수, 걸린 시간
  - 글은 모두 앞 200자만 보냄 (`harness_common.py`의 `LF_TEXT_MAX`)
  - 실습 데이터는 가상 사내 자료 → 회사 실제 자료를 보낼 때는 사내 보안 규정을 먼저 확인
- 화면에서 보는 곳
  - 트레이스 목록: 태그 `ex08`이나 이름 `ex08 T09`로 찾음
  - 세션 목록: ex08 `[요약]`의 `session_id` (한 번 돌린 20건이 한 세션)
  - 트레이스를 열면 단계 트리(`run_agent` 아래 `chat`, 도구)와 단계마다 걸린 시간, 토큰 수, 점수가 보임

기호 풀이

- Langfuse Cloud: Langfuse 회사가 운영하는 Langfuse 서비스
- 지역(region): 데이터를 저장하는 곳 (EU, US, Japan 등)
- units: Hobby 요금제가 세는 기록 단위
- API 키: 프로그램이 Langfuse에 기록을 보낼 때 쓰는 열쇠 (공개 키와 비밀 키 한 쌍)
- `.env`: 키 같은 설정 값을 적어 두는 파일
- trace(트레이스): 실행 1회에 속한 기록 묶음
- observation: 트레이스 안의 단계 기록 하나 (종류 agent, generation, tool)
- session(세션): 트레이스 여러 개를 묶는 단위
- score(점수): 트레이스에 붙이는 평가 값
- `[PASS] ex08 (check)`: 키와 연결 확인 통과 표시

## 6. 따라 하기 계산 (M11)

덱 상세본 `M11_에이전트하네스II_III`의 장 '5회 중 3회 성공일 때 k별 값', 'pass^k의 코드 연결과 확인 질문', '③ 판정의 직관: 구간과 허용 폭'을 손으로 따라 하는 순서. ex09 `--self-test`, ex10 `--dry-run`이 같은 값으로 대조함.

pass^j 조합식 (ex09 제공 함수 `pass_hat_k`)

1. 과업 하나를 n번 돌려 성공 수 c를 셈
   - 예: O O O X X → n = 5, c = 3
2. n번 가운데 j번을 고르는 방법의 수 C(n, j)를 셈
   - C(5, 1) = 5, C(5, 2) = 10, C(5, 3) = 10
3. 그중 고른 j번이 모두 성공인 방법의 수 C(c, j)를 셈
   - C(3, 1) = 3, C(3, 2) = 3, C(3, 3) = 1
4. pass^j = C(c, j) ÷ C(n, j)
   - j = 1: 3 ÷ 5 = 0.6
   - j = 2: 3 ÷ 10 = 0.3
   - j = 3: 1 ÷ 10 = 0.1
5. 읽는 법
   - j = 1이면 pass@1(성공 비율)과 같음
   - j = n이면 'n번 모두 성공'인지(1 또는 0)와 같음
   - j가 커질수록 값이 작아짐 → 매번 성공해야 하는 일에서는 pass@1보다 낮게 봐야 함
6. 확인: O O X X, j = 2 → C(2, 2) ÷ C(4, 2) = 1 ÷ 6

95% 구간 (ex10 제공 함수, 복원추출 2,000번)

1. 과업마다 차이 = 변경 후 성공률 − 기준선 성공률 (과업 20건이면 20개)
2. delta = 차이 20개의 평균
3. 차이 20개에서 하나 뽑고 다시 넣기를 20번 → 그 평균 하나
4. 3을 2,000번 → 평균 2,000개
5. 2,000개를 작은 순으로 세움
   - 2.5% 자리(앞의 50개를 넘긴 51번째)가 아래 끝
   - 97.5% 자리(앞에서 1,950번째)가 위 끝
6. 판정 (허용 폭 m = 0.05)
   - 구간 전체가 +m보다 위: IMPROVED
   - 구간 전체가 −m보다 아래: REGRESSION
   - 그 밖: NO_SIGNIFICANT_CHANGE
7. 결과는 `results/ex10_verdict.json`의 `delta`, `ci95`, `verdict`에서 확인

기호 풀이

- n: 과업 하나의 시행 수
- c: n번 가운데 성공한 수
- j: 함께 고르는 시행 수
- C(a, b): a개 가운데 b개를 고르는 방법의 수
- pass@1: 성공한 시행 수 ÷ 전체 시행 수
- pass^j: 고른 j번이 모두 성공일 확률
- 복원추출: 뽑은 것을 다시 넣고 뽑기
- delta: 과업별 차이의 평균
- ci95: 95% 구간 [아래 끝, 위 끝]
- m: 허용 폭(이만큼의 차이는 변화로 치지 않음)

## 7. 포트와 GPU 메모리 참고

| 포트 | 서버 | 쓰는 실습 | 켜고 끄기 |
|---|---|---|---|
| 9580 | llama-server(글, 이미지, 도구 호출) | ex00, ex01~ex10 | 실습이 켜고 끔 |
| 9590 | MCP 서버 HTTP 모드(선택) | `ex06_mcp_server_q.py --http` | 직접 켜고 Ctrl+C로 끔 |

- ex06 기본 실행은 MCP 서버를 포트 없이(stdio) 띄우므로 9590을 쓰지 않음
- 실습 포트는 모두 9500~9600 범위
- 8000, 8001, 8081, 8501, 8888은 Pod가 쓰는 포트라 쓰지 않음
- llama-server는 한 번에 하나만 → 실습 하나가 끝난 뒤 다음 실습 실행
- GPU 메모리 최대 사용량 (GPU 메모리 16GB인 PC에서 잰 어림값, 화면 표시가 쓰는 약 1GB 포함)
  - 서버 하나가 약 5,000 MiB (ex01~ex10 모두 4,900~5,200 MiB)
- 환경 점검은 GPU 메모리 8,000 MiB 이상을 기준으로 봄

기호 풀이

- 9580 등: 포트 번호
- stdio: 프로그램끼리 표준 입출력으로 주고받는 방식
- HTTP: 웹 요청 방식
- MiB: 2^20바이트

## 8. 막혔을 때
- 서버가 남았을 때 (중간에 멈춤, `포트 9580를 이미 쓰는 중` 오류, ex00의 GPU 사용 중 경고)
  ```bash
  pkill -f llama-server       # 남은 llama-server 종료
  nvidia-smi                  # GPU 메모리가 비었는지 확인
  ```
  - 포트 9590이 남았으면 `ex06_mcp_server_q.py --http`를 띄운 터미널에서 Ctrl+C
  - 그래도 남았으면 `pkill -f ex06_mcp_server`
  - 어떤 프로그램이 포트를 쓰는지: `ss -ltnp | grep :9580`(번호만 바꿈)
  - llama-server나 실습 파이썬이 아닌 프로그램(nginx 등 Pod 기본 프로그램)이 쓰는 중이면 끄지 말고 강사에게 알림
- `llama-server를 찾지 못함`(ex00 또는 실습)
  - `cat /workspace/setup_status.txt`의 `llama` 줄 확인
  - `[실패]`가 있거나 1절을 `--no-llama`로만 돌렸으면 1절 명령을 다시 실행 → `source ~/.bashrc`
  - 빌드 중(`[진행 중] llama.cpp 빌드 중`)이면 끝날 때까지 `--self-test` 실행 진행
- ex00 `LLM 서버` 줄이 `[실패]`일 때 (서버가 뜨지 않음, 이미지 답이나 도구 호출이 예상과 다름)
  - `pkill -f llama-server` 뒤 `pyc ex00_env_check.py` 다시 실행
  - 그래도 실패하면 `results/logs/ex00_llm.log`를 강사에게 보여 줌
- ex00 `패키지` 줄이 `[실패]`일 때 (PIL, pypdf, rapidocr_onnxruntime, fastmcp 등 불러오기 실패)
  - 이유: 볼륨의 `_shared/pod_setup_uv_linux.sh`가 `week6/uv.lock`을 찾지 않는 옛 파일일 수 있음
  - 확인: 아래 명령이 0을 출력하면 옛 파일
  ```bash
  grep -c week6 /workspace/ax_courses/_shared/pod_setup_uv_linux.sh
  ```
  - 조치: 0-2대로 이번 zip을 다시 풀어 `_shared/pod_setup_uv_linux.sh`를 덮어쓴 뒤 1절부터 다시
    - 다시 풀면 고친 `_q.py`도 덮어씀 → TODO를 채운 파일은 먼저 다른 이름으로 복사 (예: `cp ex01_vlm_image_qa_q.py ex01_mine.py`)
  - 새 파일인데도 실패하면 `cat /workspace/setup_status.txt`와 ex00 화면을 강사에게 보여 줌
- ex00 `패키지` 줄의 실패 글에 `libGL`이 보일 때: 옛 파일 확인 없이 강사에게 알림
  - 기다리는 동안 M11 실습(ex08 `--check`, ex09 `--self-test`, ex10 `--dry-run`)부터 진행 (M9, M10 실습 파일은 OCR 패키지를 불러와 같은 오류로 멈춤)
- ex06, ex07이 `MCP 서버 연결 실패`로 끝날 때: `ex06_mcp_server_q.py`의 TODO(1)을 채운 뒤 다시 실행
- ex06이 멈춘 것처럼 오래 걸릴 때
  - `--no-llm`은 약 21초 걸림 → 1분 넘게 화면이 그대로면 Ctrl+C 뒤 다시 실행
  - 다른 터미널에 띄워 둔 `ex06_mcp_server_q.py`가 있으면 Ctrl+C로 끄고 다시 실행
- ex08이 `Langfuse 키 없음`으로 끝날 때: 5절의 4대로 `week6/.env` 작성 (파일 이름이 `.env.example`이 아니라 `.env`인지 확인)
- ex08이 `Langfuse 접속 실패(…)`로 끝날 때
  - `UnauthorizedError`: 키 두 개가 Langfuse 화면의 값과 다름 → 앞뒤 빈칸 없이 다시 붙여 넣음
  - `ConnectError` 등: `LANGFUSE_BASE_URL`이 가입한 지역 주소인지, 오타가 없는지 확인
- ex08 트레이스가 Langfuse 화면에 없을 때
  - 잠시 뒤 새로고침
  - 화면에서 고른 프로젝트가 키를 만든 프로젝트인지 확인
- ex10이 `[PASS]` 뒤 종료 코드 1로 끝날 때: 차단 판정이라 정상 (`results/ex10_verdict.json` 확인)
- ex03이 `results/ex02_page_texts.json 없음`으로 멈출 때
  - ex02를 먼저 실행 (이 파일은 ex02 기본 실행이 저장)
- 모델을 못 찾을 때(`HF 캐시에 없음`): `pyc tools_fetch.py` 다시 실행(받은 부분은 이어서 받음)
- 디스크 부족(`No space left`, tools_fetch의 `[건너뜀]`)
  - 확인 `df -h /root`
  - 강사에게 알림(Container Disk 확장)
- `pyc`, `hf`: command not found → 1절 준비 스크립트 실행 후 `source ~/.bashrc`
- 1절 준비 스크립트가 `uv.lock 없음`으로 멈출 때: 0절 확인 (`week6` 폴더가 있어야 함)
- `data/... 없음`(ex00 데이터 줄): 교재가 덜 풀림 → 0절 확인
- 해결되지 않으면 화면 전체를 강사에게 보여 줌

기호 풀이

- pkill -f: 이름이 들어간 프로세스를 종료하는 명령
- ss -ltnp: 열려 있는 포트와 프로그램을 보여 주는 명령
- nvidia-smi: GPU 상태 확인 명령
- nginx: 웹 서버 프로그램
- libGL: 화면 그리기용 라이브러리
- df -h: 디스크 여유를 보여 주는 명령
- grep -c: 파일에서 글자가 든 줄 수를 세는 명령

## 9. 수업 종료
- 끄기 전: `nvidia-smi`로 남은 서버 확인, 남았으면 `pkill -f llama-server`
- 남는 것(글로벌 볼륨)
  - `/workspace/ax_courses/week6`의 코드와 `results/`, `.env`(Langfuse 키)
  - Langfuse Cloud의 트레이스 (Hobby 요금제는 지난 30일 데이터 조회)
  - llama.cpp 빌드 사본(1절에서 새로 빌드했다면 `/workspace/`에 저장됨)
- 사라지는 것(컨테이너 디스크)
  - 공용 venv, `pyc`, `hf`
  - 모델(`/root/hf`)
  - `/root/llama.cpp`
  - 다음에 Pod를 켜면 0-1(접속)과 1, 2절부터 다시 실행
- 교재 zip은 다시 풀지 않음(고친 `_q.py`를 덮어씀)
- 내 PC로 받기: VS Code 탐색기에서 파일 우클릭 → Download
