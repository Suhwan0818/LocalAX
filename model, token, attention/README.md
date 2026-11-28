# 01 LLM과 Transformer — 모델 · 토큰 · Attention

모델 로드와 다음 토큰 예측, 바이트 BPE 토크나이저, 모델별 한국어 토큰 비용, Attention·인과 마스크를 직접 다루는 실습 폴더입니다.
`_q.py` 파일은 `TODO`를 채워 완성하는 문제 파일입니다.
정답 코드는 [`mini_gpt, Qwen_3.0_0.6b/`](../mini_gpt,%20Qwen_3.0_0.6b/)에 같은 번호로 있음 → 막히면 그쪽과 대조.

작업 폴더: `/workspace/w01` (본인 GitHub 저장소). 모든 명령은 이 폴더 안에서 실행.

## 0. 환경 준비 (매 Pod 1회)
```bash
grep -q HF_HOME ~/.bashrc || echo 'export HF_HOME=/workspace/hf' >> ~/.bashrc
export HF_HOME=/workspace/hf
cp .env.example .env
uv venv --clear --system-site-packages --python /usr/bin/python3.12
uv sync --inexact
git config --global user.name "이름"
git config --global user.email "메일주소"
```

## 1. 모델·토크나이저 다운로드
```bash
uv run hf download Qwen/Qwen3-0.6B
uv run hf download Qwen/Qwen3.5-0.8B
uv run python tools_fetch.py
```

## 2. 사전 점검 (수정 없이 실행만)
```bash
mkdir -p results
uv run python ex00a_local_env_check_q.py --out results/ex00a_local_env_check.json   # uv·Git·.gitignore·.env
uv run python ex00b_gpu_env_check_q.py --out results/ex00b_gpu_env.json             # GPU·CUDA·torch
uv run python ex00c_model_data_check_q.py                                            # 모델 캐시·data 확인
```
FAIL·`[환경 조치 필요]`가 나오면 코드가 아니라 환경 문제. 코드는 고치지 말고 표의 조치 문구를 따를 것.

## 3. 실습 실행
```bash
uv run python ex01_model_load_q.py --out results/ex01.json
uv run python ex21_bpe_train_q.py --corpus data/ex21_corpus_ko.txt --merges 300
uv run python ex21_bpe_train_q.py --corpus data/ex21_corpus_en.txt --merges 300
uv run python ex22_token_cost_q.py --text data/tinystories_ko_sample.txt --n-lines 2000
uv run python ex31_attention_q.py                    # GPU 없으면 --device cpu --max-T 1024
```

| 파일 | 내용 | 산출물 |
|---|---|---|
| ex00a_local_env_check_q.py | uv·Python·Git·.gitignore·.env 점검 | results/ex00a_local_env_check.json |
| ex00b_gpu_env_check_q.py | GPU·CUDA·VRAM 점검, bf16 TFLOPS·대역폭 실측 | results/ex00b_gpu_env.json |
| ex00c_model_data_check_q.py | HF 캐시 모델·실습 데이터 확인 | (화면 출력) |
| ex01_model_load_q.py | Qwen3-0.6B vs Qwen3.5-0.8B config 비교, 다음 토큰 top-5, greedy 생성 | results/ex01.json |
| ex21_bpe_train_q.py | 바이트 BPE 직접 학습 · encode/decode 왕복 · HF tokenizers 대조 | results/ex21_bpe.json |
| ex22_token_cost_q.py | 토크나이저별 한국어 토큰 밀도 · 한/영 배율 · 비용 계산 | results/ex22_tokens.json · png |
| ex31_attention_q.py | attn() · CausalMHA 구현, SDPA 대조, 미래 누설 검사 | results/ex31_attention.json |
| tools_fetch.py | ex22용 토크나이저·tiktoken 인코딩 다운로드 | HF 캐시 |

## 4. 복습 포인트

### ex01 모델 로드
- 디코더 전용 모델 = 토큰을 넣으면 **다음 토큰 확률분포**를 냄 → `softmax(logits[-1])`의 top-5를 보면 모델이 뭘 고민하는지 보임
- greedy 생성 = 매번 확률 1위를 골라 뒤에 붙이고 다시 넣기. 직접 짠 루프와 `model.generate` 결과가 같아야 함
- config에서 층 수 · hidden · vocab · head 수를 읽어 두 모델 구조를 비교

### ex21 BPE 토크나이저
- 바이트(0~255)에서 시작 → 가장 자주 붙어 나오는 쌍을 새 토큰으로 합치기를 `--merges`번 반복
  - `get_stats`: 인접 쌍 빈도 세기 · `merge`: 그 쌍을 새 토큰 id로 바꾸기
- 확인용 예: `"aaabdaaabac"` 3회 병합 → `[258, 100, 258, 97, 99]`
- `decode(encode(s)) == s`가 항상 성립해야 함 (바이트 단위라 어떤 글자도 깨지지 않음)
- 한국어는 한 글자가 UTF-8로 3바이트 → 같은 병합 횟수면 영어보다 토큰이 많이 나옴

### ex22 토큰 비용
- 토큰 밀도 = 토큰 ÷ 1,000자 · 한/영 배율 = 같은 뜻 한국어 토큰 ÷ 영어 토큰
- 같은 문장도 토크나이저마다 토큰 수가 다름 → API 비용, 컨텍스트 길이가 다 달라짐
- 비용 = (입력 토큰 × 입력 단가 + 출력 토큰 × 출력 단가) × 요청 수

### ex31 Attention
- `attn()` 5줄: 점수 `q @ kᵀ` → `÷ √hs` → 인과 마스크(`tril`, 미래는 -inf) → softmax → `@ v`
- √hs로 나누는 이유: 차원이 커지면 점수가 커져 softmax가 한쪽으로 쏠림
- PyTorch SDPA(`scaled_dot_product_attention`)와 `allclose`로 대조
- 누설 검사: 미래 입력 `x[:, 3:]`를 바꿔도 과거 출력 `y[:, :3]`이 그대로여야 마스크가 제대로 된 것
- Multi-Head: `(B, T, C)` → `view` · `transpose`로 `(B, H, T, hs)` 나눔 → 헤드별 attention → 다시 합쳐서 proj
- 계산량은 T²에 비례 → T를 늘려 보면 시간, 메모리가 제곱으로 늘어남
