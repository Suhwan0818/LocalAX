# LocalAX

로컬 LLM을 바닥부터 끝까지 직접 만져 보는 실습 저장소입니다.
Transformer 원리 → 추론과 양자화 → 서빙 엔진 → 서빙 인프라 · RAG → 멀티모달 · 에이전트 → 보안 · 파인튜닝 순서로 진행하며, 실행 환경은 RunPod GPU Pod(Ubuntu · CUDA 12.8+)입니다.

복습용으로 계속 꺼내 보려고 정리해 둔 곳. 회차별 폴더 README에 실행 방법과 핵심 개념을 적어 둠.

---

## 전체 흐름

```
1~2회차  Transformer 원리      모델 로드 · 토크나이저 · Attention · 미니 GPT
   ↓
3회차    추론과 양자화         llama-server · 프롬프트 · 샘플러 · Dense vs MoE
   ↓
4회차    양자화 · 서빙 엔진    vLLM · TTFT · 추측 디코딩 · 배칭 · KLD · 프리픽스 캐시
   ↓
5회차    서빙 인프라 · RAG     컨테이너 · 게이트웨이 · 오프라인 반입 · RAG · GraphRAG
   ↓
6회차    멀티모달 · 에이전트   VLM · OCR vs VLM · 에이전트 루프 · 예산 · MCP · 평가 하네스
   ↓
7회차    보안 · 파인튜닝       도구 가드 · 간접 인젝션 · SFT 마스킹 · QLoRA · 증류 · GRPO · 멀티 LoRA
```

## 폴더 구성

| 회차 | 폴더 | 주제 | 주요 실습 |
|---|---|---|---|
| 1 | [`model, token, attention/`](./model,%20token,%20attention/) | 모델 · 토큰 · Attention | 환경 점검 · 모델 로드 · BPE 학습 · 토큰 비용 · Attention 구현 |
| 2 | [`mini_gpt, Qwen_3.0_0.6b/`](./mini_gpt,%20Qwen_3.0_0.6b/) | 미니 GPT · Qwen3-0.6B | 미니 GPT 조립과 학습 · 인과 마스크 제거 실험 |
| 3 | [`Inference-and-Quantization/`](./Inference-and-Quantization/) | 추론 원리 · 양자화 | llama-server로 GGUF 구동 · 프롬프트 설계 · 샘플러 직접 구현 · Dense vs MoE |
| 3 | [`vide_coding_tester/`](./vide_coding_tester/) | 미니 프로젝트 | VRAM 계산기 · 샘플링 놀이터 (바이브 코딩) |
| 4 | [`quant_kld, prefix_cache/`](./quant_kld,%20prefix_cache/) | 양자화 · 서빙 엔진 | vLLM 서버 · 동시 부하 TTFT · 추측 디코딩 · 배칭 시뮬레이터 · 양자화 KLD · 프리픽스 캐시 |
| 5 | [`Infra, RAG, GraphRAG/`](./Infra,%20RAG,%20GraphRAG/) | 서빙 인프라 · RAG · GraphRAG | compose 검사 · FastAPI 게이트웨이 · 폐쇄망 반입 · 검색 사다리 · 인용 RAG · 지식 그래프 · 라우터 |
| 6 | [`multimodal, agent/`](./multimodal,%20agent/) | 멀티모달 · 에이전트 하네스 | 이미지 토큰 · OCR vs VLM · 멀티모달 검색 · 에이전트 루프 · 예산 실험 · MCP · 트레이싱 · pass@k · 회귀 판정 |
| 7 | [`fine_tuning, security/`](./fine_tuning,%20security/) | 에이전트 보안 · 파인튜닝 | 도구 가드 · 간접 인젝션 · 방어 ASR · SFT 마스킹 · QLoRA · 전후 비교 · 증류 · GRPO · 멀티 LoRA |
| - | [`_shared/`](./_shared/) | 공용 | Pod 준비 스크립트(`pod_setup_uv_linux.sh`) · llama.cpp 빌드 묶음 |

각 폴더는 독립된 uv 프로젝트(`pyproject.toml` · `uv.lock`).

---

## 회차별 핵심 한 줄

| 회차 | 이것만은 기억 |
|---|---|
| 1 | 모델은 결국 "다음 토큰 확률"을 내는 함수. 토크나이저에 따라 같은 한국어 문장도 토큰 수(=비용)가 다름 |
| 2 | 인과 마스크가 없으면 미래 토큰을 훔쳐봐서 학습 loss만 좋아지고 생성은 망가짐 |
| 3 | 샘플러(temperature · top-k · top-p)는 확률 분포를 깎는 순서가 중요. MoE는 총 파라미터보다 활성 파라미터가 속도를 정함 |
| 4 | 서빙 성능은 TTFT와 처리량. 연속 배칭 + PagedAttention이 vLLM의 핵심, 양자화 손실은 KLD로 잼 |
| 5 | 엔진 앞에 게이트웨이(폴백 · 429 · 로그). RAG는 recall부터 재고, 오답은 검색 실패 / 생성 실패로 나눠서 봄. 멀티홉, 전역 질문은 그래프 검색 |
| 6 | 에이전트 = 모델 호출 → 도구 실행 → 결과 되돌려 넣기 반복. 실패는 오류 봉투로 돌려주고, 예산 없으면 누적 비용이 곡선으로 터짐. 평가는 pass@k 말고 pass^k(매번 되나) |
| 7 | 모델이 만든 인자, 도구가 읽어 온 문서는 믿지 않음(가드 · 격리). 파인튜닝은 응답 토큰만 학습(마스킹), QLoRA면 8B도 약 4GB, 학습 후엔 망각부터 확인 |

---

## 복습하는 법

1. 루트 README의 "이것만은 기억" 한 줄을 먼저 읽고 감 잡기
2. 회차 폴더 README의 **복습 포인트**에서 식, 표, 예 숫자 확인
3. `_q.py`(또는 `_sol.py`)에서 TODO 함수 하나를 지우고 다시 짜 보기
4. `--self-test` / `--dry-run`으로 손계산과 맞는지 확인 (GPU 없이 됨)
5. Pod에서 본 실행 → `results/`의 숫자를 README 예와 견줘 보기

폴더 README는 모두 같은 순서: **한눈에 보기 → 실행 순서 → 복습 포인트 → 막혔을 때 메모** (1~2회차는 원래 형식에 복습 포인트만 덧붙임)

---

## 빠른 시작

**1~2회차** (폴더 안에서 uv로 직접)
```bash
cd "model, token, attention"            # 또는 "mini_gpt, Qwen_3.0_0.6b"
uv venv --system-site-packages --python /usr/bin/python3.12
uv sync --inexact
uv run hf download Qwen/Qwen3-0.6B
uv run python tools_fetch.py
```

**3~7회차** (공용 venv + `pyc` 단축 명령)
```bash
bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh   # Pod를 켤 때마다
cd /workspace/ax_courses/week6                             # 회차 폴더로
pyc ex00_env_check.py                                      # 환경 점검부터
```
- 자세한 순서는 각 폴더의 `README.md` / `README_LINUX.md`
- `_q.py` = TODO를 채우는 문제 파일, `_sol.py` = 정답 파일

## 메모

- `.env`는 `.env.example`을 복사해 만들고(`HF_TOKEN` 권장, 6회차 ex08은 Langfuse 키), Git에는 올리지 않음
- 대부분의 `_q.py`에 `--self-test`가 있음 → GPU 없이 손계산부터 맞춰 보고 본 실행
- `.venv/` · `__pycache__/` · `models/` · `.env`는 `.gitignore`로 모든 하위 폴더에서 제외
- Pod를 끄면 `/root`(컨테이너 디스크)는 사라지고 `/workspace`(글로벌 볼륨)만 남음 → 코드와 결과는 `/workspace`에
