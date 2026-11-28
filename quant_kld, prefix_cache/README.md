# 04 양자화 · 서빙 엔진

모델을 **얼마나 줄여도 되는지**(M4 양자화, KLD)와 **여러 명이 동시에 쓸 때 어떻게 빠르게 돌리는지**(M5 서빙 엔진: vLLM, 배칭, 추측 디코딩, 프리픽스 캐시)를 직접 재 보는 실습 폴더입니다.
`_q.py` 파일의 TODO는 모두 채워 둔 상태. 복습할 때는 각 파일 docstring의 '구현한 함수' 부분만 지우고 다시 짜 보면 됨.

- 실행 위치는 Pod의 교재 폴더, 파이썬 실행은 모두 `pyc 파일명`
- 실습 포트는 9500~9600 (8000, 8001, 8081, 8501, 8888은 Pod가 써서 피함)
- **추론 서버는 한 번에 하나만**: llama-server, vLLM, SGLang 중 떠 있는 게 있으면 끄고 다음 걸 켤 것

---

## 한눈에 보기

| 모듈 | 파일 | 한 줄 요약 | GPU |
|---|---|---|---|
| 준비 | ex00_env_check.py | 환경 점검 (llama.cpp, 포트, 모델, vLLM venv) | - |
| M5 | ex01_vllm_server_q.py | vLLM 기동 노브 + KV 캐시 예산 손계산 vs 기동 로그 | `--dry-run`은 X |
| M5 | ex02_load_ttft_q.py | 동시 1→32명 부하: llama-server vs vLLM의 TTFT, P95, 처리량 | O |
| M5 | ex03_spec_decode_q.py | 추측 디코딩: 없음 / 초안 모델 / n-gram 비교 | O |
| M5 | ex04_batching_sim_q.py | 정적 vs 연속 배칭, 연속 할당 vs PagedAttention 시뮬레이터 | X |
| M4 | ex05_quant_kld_q.py | 양자화 6종 GGUF 만들고 KLD, 속도, VRAM 측정 → 무릎점 찾기 | `--self-test`는 X |
| M5 | ex06_prefix_cache_q.py | 긴 공통 시스템 프롬프트에서 프리픽스 캐시 on / off TTFT | O |

### 셸 스크립트

| 파일 | 하는 일 |
|---|---|
| setup_vllm.sh | vLLM 전용 venv 설치 (`/root/venvs/vllm`, Pod 켤 때마다, `--bg`로 백그라운드) |
| start_vllm_server.sh / start_sglang_server.sh | vLLM(포트 9500) / SGLang(포트 9530) 서버 켜기 |
| wait_server.sh | 서버 준비될 때까지 대기 (`bash wait_server.sh vllm`) |
| stop_server.sh | 서버 끄기 (`bash stop_server.sh vllm`) |

---

## 실행 순서

```bash
# 준비 (Pod를 켤 때마다)
bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh
bash setup_vllm.sh --bg            # vLLM 설치는 오래 걸려서 먼저 백그라운드로 걸어 둠
pyc tools_fetch.py                 # 모델 받기
pyc ex00_env_check.py              # 마지막 줄 [PASS] ex00 확인

# GPU 없이 먼저
pyc ex01_vllm_server_q.py --dry-run
pyc ex04_batching_sim_q.py
pyc ex05_quant_kld_q.py --self-test

# M4 양자화
pyc ex05_quant_kld_q.py            # build → measure → plot (빠르게: --chunks 20)

# M5 서빙 엔진 (llama-server 쪽)
pyc ex02_load_ttft_q.py --launch-llama
pyc ex03_spec_decode_q.py
pyc ex06_prefix_cache_q.py

# M5 서빙 엔진 (vLLM 쪽, setup_vllm.sh가 [성공]인 뒤에)
tail -n 1 /workspace/setup_vllm.log
pyc ex01_vllm_server_q.py
bash start_vllm_server.sh && bash wait_server.sh vllm
pyc ex02_load_ttft_q.py --base-url http://127.0.0.1:9500/v1 --model local-llm --label vllm
bash stop_server.sh vllm
```

결과는 모두 `results/`에 json, csv, png로 남음.

---

## 복습 포인트

### M4 양자화 (ex05)

- 변형 6종: F16 → Q8_0, Q6_K, Q4_K_M, Q3_K_M, IQ3_XXS(+imatrix)
- **bpw** = 파일 바이트 × 8 ÷ 파라미터 수 (가중치 하나당 몇 비트인지)
- **KLD** = Σ P × ln(P ÷ Q). 원본(F16) 분포 P와 양자화 모델 분포 Q가 얼마나 다른지, 같으면 0
  - PPL만 보면 평균에 묻히는 차이를 KLD가 잡아 줌. 99%, 99.9% 값(꼬리)도 같이 볼 것
- **flips** = 기준(Q8_0) 대비 정답 ↔ 오답이 바뀐 문항 수
- **무릎점** = 평균 KLD가 한 단계에 0.05 이상 뛰기 직전 변형 → "여기까지는 줄여도 됨"
- imatrix(중요도 행렬): 보정 데이터로 중요한 가중치를 덜 깎음 → 3비트급에서 차이가 큼

### M5 서빙 엔진

**ex01 vLLM 기동과 KV 예산**
- 핵심 노브 3개
  - `--gpu-memory-utilization 0.85`: GPU 메모리 중 vLLM이 잡을 비율 (24GB면 약 20.4GB)
  - `--max-model-len 8192`: 요청 1건 최대 길이
  - `--max-num-seqs 64`: 동시 요청 상한
- 토큰 1개의 KV 바이트 = **2(K, V) × 층 × KV 헤드 × 헤드 차원 × 값 바이트**
  - Qwen3-4B: 2 × 36 × 8 × 128 × 2 = 147,456바이트 (144 KiB)
- KV 캐시 토큰 수 ≈ (예약 메모리 − 가중치 − 여유분) ÷ 토큰당 KV 바이트
- 최대 동시성 = KV 캐시 토큰 수 ÷ 8,192 → 기동 로그 값과 손계산을 대조

**ex02 부하 테스트**
- TTFT(첫 토큰까지), E2E(마지막 토큰까지), tok/s(처리량)를 동시성 1~32에서 잼
- 평균 말고 **P50, P95**로 봄. P_p = 작은 쪽부터 올림(p × n ÷ 100)번째 값
- 공정 비교: 같은 프롬프트, max_tokens, temperature 0. 양자화가 다르면 표에 밝힘
- llama-server는 `-np`(슬롯 수)가 동시성 상한. vLLM은 동시성이 올라가도 처리량이 같이 올라감 (연속 배칭 + PagedAttention)

**ex03 추측 디코딩**
- 작은 모델(초안)이나 n-gram이 몇 토큰 먼저 제안 → 큰 모델(타깃)이 한 번에 검증
- 수락률 = 수락된 초안 토큰 ÷ 제안한 초안 토큰
- 입력을 반복하는 작업(코드 편집)에서 효과 큼, 자유 서술에서는 작음
- temperature 0이면 출력이 타깃 단독과 **같아야 함** → 품질 손해 없이 속도만 올리는 기법

**ex04 배칭 시뮬레이터**
- 정적 배칭: 배치 안에서 제일 긴 요청이 끝날 때까지 다 기다림 → 슬롯이 놀음
- 연속 배칭: 끝난 자리에 바로 새 요청을 넣음 → 스텝당 토큰, 슬롯 사용률이 올라가고 대기가 줄어듦
- KV 낭비율 = 1 − (실제 사용 ÷ 예약)
  - 연속 할당: 요청마다 최대 길이(2048)를 통째로 잡음 → 대부분 낭비
  - PagedAttention: 16토큰 블록 단위로 필요한 만큼만. 블록 수 = 올림(토큰 ÷ 16) → 마지막 블록 자투리만 낭비

**ex06 프리픽스 캐시**
- 같은 시스템 프롬프트(약 2.6k 토큰)로 시작하는 질문 8개를 캐시 off / on으로 보냄
- on이면 공통 앞부분의 KV를 다시 씀 → prompt_n(새로 프리필한 토큰)이 확 줄고 TTFT가 빨라짐
- SGLang RadixAttention, vLLM automatic prefix caching이 같은 원리

---

## 막혔을 때 메모

- 포트가 이미 쓰는 중 → `bash stop_server.sh vllm` (또는 sglang), 떠 있는 llama-server도 확인
- vLLM 실습인데 실행 파일이 없음 → `tail -n 1 /workspace/setup_vllm.log`가 [성공]인지. Pod를 새로 켰으면 다시 설치해야 함 (`/root`는 꺼지면 사라짐)
- ex05가 오래 걸림 → `--chunks 20`으로 줄이거나 `--stage`로 단계를 나눠 실행
- GPU가 24GB가 아니면 ex01 손계산 기준을 `VRAM_GB=46 pyc ex01_vllm_server_q.py --dry-run`처럼 바꿈
