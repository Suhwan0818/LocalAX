# 06 멀티모달 · 에이전트 하네스

이미지와 PDF를 읽는 **멀티모달**(M9)부터 프레임워크 없이 짜는 **에이전트 루프**(M10), 그리고 그 에이전트를 **추적하고 평가하는 하네스**(M11)까지 다루는 실습 폴더입니다.
`_q.py` 파일의 TODO는 모두 채워 둔 상태. 복습할 때는 TODO 자리만 지우고 다시 짜 보면 됨.

- Pod에서는 교재 zip을 풀면 폴더 이름이 `week6` → 실행 위치는 `/workspace/ax_courses/week6`
- Pod 접속, 준비, 모델 다운로드, 막혔을 때 대처는 [README_LINUX.md](./README_LINUX.md)에 자세히 있음
- 도구 계약(인자 조건, 오류 봉투 꼴)은 [TOOLS.md](./TOOLS.md)
- 파이썬 실행은 모두 `pyc 파일명`

---

## 한눈에 보기

| 모듈 | 파일 | 한 줄 요약 |
|---|---|---|
| 준비 | ex00_env_check.py | 환경 점검, 수정 없이 실행만 |
| M9 | ex01_vlm_image_qa_q.py | VLM 이미지 질의 + 해상도별 이미지 토큰 수, 지연 |
| M9 | ex02_ocr_vs_vlm_q.py | 같은 PDF를 글자층 / OCR / VLM 세 경로로 읽고 비교, 양식 추출 |
| M9 | ex03_mm_search_qa_q.py | 쪽 검색 → VLM 답 생성, 실패를 파싱 / 검색 / 생성으로 나누기 |
| M10 | ex04_agent_loop_q.py | 프레임워크 없이 에이전트 루프: 호출 → 실행 → 되돌려 넣기 → 종료 |
| M10 | ex05_budget_ablation_q.py | 예산, 맴돌기 감지를 하나씩 빼며 비용이 어떻게 터지는지 |
| M10 | ex06_mcp_server_q.py / ex06_mcp_client_q.py | 검색 도구를 MCP로 내놓고, 루프 코드는 그대로 연결 |
| M10 | ex07_agent_vs_vlm_q.py | (선택) 전부 VLM vs VLM을 필요할 때만 부르는 에이전트 |
| M11 | ex08_tracing_q.py | Langfuse로 궤적 기록, 지연 분해 (완성 코드, TODO 없음) |
| M11 | ex09_eval_harness_q.py | 과업셋 × 반복 실행, pass@1 · pass@k · pass^k |
| M11 | ex10_regression_q.py | 프롬프트, 도구 설명을 바꾼 뒤 회귀인지 판정 |

---

## 실행 순서

```bash
pyc ex00_env_check.py

# M9 멀티모달: --self-test 먼저 (GPU 없이 손계산 대조)
pyc ex01_vlm_image_qa_q.py --self-test && pyc ex01_vlm_image_qa_q.py
pyc ex02_ocr_vs_vlm_q.py --self-test   && pyc ex02_ocr_vs_vlm_q.py
pyc ex03_mm_search_qa_q.py --self-test && pyc ex03_mm_search_qa_q.py

# M10 에이전트
pyc ex04_agent_loop_q.py --self-test      && pyc ex04_agent_loop_q.py
pyc ex05_budget_ablation_q.py --self-test && pyc ex05_budget_ablation_q.py
pyc ex06_mcp_client_q.py --no-llm         && pyc ex06_mcp_client_q.py
pyc ex07_agent_vs_vlm_q.py --self-test    && pyc ex07_agent_vs_vlm_q.py   # 선택

# M11 하네스
pyc ex08_tracing_q.py --check && pyc ex08_tracing_q.py   # .env에 Langfuse 키 필요 (README_LINUX 5절)
pyc ex09_eval_harness_q.py --self-test && pyc ex09_eval_harness_q.py
pyc ex10_regression_q.py --dry-run && pyc ex10_regression_q.py   # 반드시 ex09 다음에
```

- ex08은 `cp .env.example .env` 후 Langfuse 키를 채워야 함. `.env`는 Git에 안 올라감
- 결과는 모두 `results/`

---

## 복습 포인트 (TODO별 핵심)

### M9 멀티모달

**ex01 이미지 토큰**
- 이미지 토큰 수 ≈ (가로 ÷ 32) × (세로 ÷ 32). 640×896 → 20 × 28 = 560
- 긴 변이 2배면 토큰은 **4배**. 해상도 올리는 게 공짜가 아님
- 요청 토큰 = 글 + 이미지 + 출력. 이미지 몫은 '이미지 넣은 프롬프트 − 글만 넣은 프롬프트'로 구함

**ex02 세 경로 비교**
- A(글자층) → 싸고 빠름, 스캔, 차트는 못 읽음 / C(VLM) → 비싸지만 다 읽음
- 라우팅: A가 값을 내면 A, 못 내면(None) C. 단, A가 **틀린 값**을 내면 이 규칙으로 못 잡음
- 양식 채점: 가려진 칸, 빈 칸은 추측하지 말고 null로 내야 정답

**ex03 멀티모달 검색**
- r1 = 1위가 정답 쪽인가, r3 = 상위 3 안에 정답 쪽이 있나
- 실패 3분할 (이게 핵심)

| 상황 | 판정 | 고칠 곳 |
|---|---|---|
| 1위가 정답 쪽인데 답이 틀림 | 생성 실패 | 프롬프트, 모델 |
| 정답 쪽 글에 질문 단어가 절반 이상 있는데 순위가 밀림 | 검색 실패 | 검색기, 랭킹 |
| 정답 쪽 글에 질문 단어가 거의 없음 | 파싱 실패 | OCR, VLM 요약 (애초에 글로 안 들어감) |

- MaxSim(ColPali류): 질의 토큰마다 가장 닮은 패치 **하나만** 골라 더함

### M10 에이전트

**ex04 루프 본체** (프레임워크 없이 15줄)
1. 모델 호출
2. 답을 assistant 메시지로 넣기
3. 도구 호출이 없으면 끝 (최종 답)
4. 호출마다 실행 → 결과를 tool 메시지로 넣고 다시 1로

- 도구 실행 전 검사: 없는 도구 → 인자 꼴 → 인자 이름 → k 범위
- 실패해도 멈추지 않고 **오류 봉투**(`code`, `message`, `retryable`, `hint`)를 돌려줌 → 모델이 보고 고쳐 부름
- 설명(description)에만 적으면 부탁, 코드가 검사해야 계약
- 비용 = 입력 × 입력 단가 + 출력 × 출력 단가 (단가가 달라서 따로 곱함)

**ex05 울타리 빼기**
- A = 예산 + 맴돌기 감지 / B = 예산만 / C = 둘 다 없음
- 입력 토큰은 반복마다 직선으로 늘어남 (고정부 + 반복당 증가 × i)
- 근데 청구는 매번 보낸 입력의 **합** → 누적 비용은 위로 휘는 곡선. 울타리 없으면 금방 터짐

**ex06 MCP**
- 서버: 함수를 도구로 등록 (함수는 괄호 없이 넘김). stdio 서버는 표준 출력이 통신용이라 print 금지
- 클라이언트: `tools/list`로 발견 → **허용 목록**에 있는 것만 루프에 연결, 밖이면 NOT_ALLOWED
- 루프 코드는 그대로, 도구 실행 함수만 MCP 호출로 갈아 끼우면 됨

**ex07 에이전트 vs 전부-VLM**
- 모든 문항을 VLM으로 읽으면 비쌈 → 에이전트가 검색 글에 답이 없을 때만 read_page(VLM)를 부름
- kind(chart, scan_table, text_table)별로 정답률과 VLM 호출 수를 같이 봐야 함

### M11 하네스

| 지표 | 계산 | 예 (T1 OOO, T2 OOX, T3 OXX, T4 XXX) |
|---|---|---|
| pass@1 | 성공 시행 ÷ 전체 시행 | 6 ÷ 12 = 0.5 |
| pass@k | 한 번이라도 성공한 과업 ÷ 과업 수 | 3 ÷ 4 = 0.75 |
| pass^k | k번 모두 성공한 과업 ÷ 과업 수 | 1 ÷ 4 = 0.25 |

- pass@k는 "한 번은 되나", pass^k는 "매번 되나". 운영에서 중요한 건 보통 pass^k
- 과업당 비용 = (입력 토큰 합 × 입력 단가 + 출력 토큰 합 × 출력 단가) ÷ 시행 수

**ex10 회귀 판정** (두 층)
- 역량셋: 과업별 성공률 차이(변경 후 − 기준선)의 평균 + 부트스트랩 구간으로 IMPROVED / REGRESSION / 차이 없음
- 차이가 0.5 이상인 과업은 big_flips로 따로 봄 (오른 것, 내린 것 둘 다)
- 회귀셋: 구간 없이 k번 **모두** 통과해야 함. 하나라도 실패 → 차단
- 실패한 시행만 다시 돌리지 않음. 모든 시행을 그대로 셈

---

## 막혔을 때 메모

- `NotImplementedError: TODO(n)를 구현할 것` → n번 TODO가 비어 있음
- ex06 클라이언트가 '서버 파일이 시작하다 멈춤' → 서버 파일(ex06_mcp_server_q.py) TODO부터 확인
- ex06에서 직접 호출과 같은 문항이 20 / 20보다 적음 → 서버에 `agent.search_docs` 말고 서버 파일의 `search_docs`를 등록했는지 확인
- ex10은 ex09 결과를 다시 씀 → ex09 먼저
- 나머지는 [README_LINUX.md](./README_LINUX.md) 8절 '막혔을 때'
