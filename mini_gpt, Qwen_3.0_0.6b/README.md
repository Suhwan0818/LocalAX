# 02 LLM과 Transformer — 미니 GPT · Qwen3-0.6B

Qwen3-0.6B 모델 로드부터 BPE 토크나이저, Attention 구현, 미니 GPT 조립·학습, 인과 마스크 제거 실험까지 이어지는 실습 폴더입니다.
각 파일의 `TODO` 구간을 채워 완성한 코드가 들어 있습니다.
ex01 · ex21 · ex22 · ex31은 [`model, token, attention/`](../model,%20token,%20attention/)의 문제 파일 정답이기도 함. 개념 복습은 그쪽 README 4절, 여기서는 ex32 · ex33 위주로 정리.

대상: RunPod 개인 Pod 24GB 이상 GPU, Ubuntu, 드라이버 CUDA 12.8+, 작업 폴더 `/workspace` (글로벌 볼륨 · 코드·결과가 남음). venv·모델은 `/root`에 두며 Pod를 끄면 사라짐(5절).

## 1. 준비
교재 zip을 `/workspace/ax_courses`에 푼 상태에서 실행(`00_사전_환경구성_복사용.md` 2-4). Pod를 새로 켤 때마다 다시 실행.
```bash
bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh --no-llama   # venv·pyc·HF_HOME 구성
```
패키지 목록은 이 폴더의 `pyproject.toml`·`uv.lock`을 씀(지우거나 고치지 말 것). `[실패]`가 없으면 설치 내용을 터미널에 적용하고 이동.
```bash
source ~/.bashrc                 # 터미널을 새로 열 때는 자동 적용
cd /workspace/ax_courses/week1   # 이 폴더가 있는 위치 · 영문 경로(비ASCII 경로 금지)
echo $HF_HOME                    # /root/hf 가 나와야 함
```

## 2. 모델·데이터 사전 다운로드
글로벌 볼륨은 파일 잠금·rename을 지원하지 않아 모델을 `/root/hf`에 받음. Pod를 끄면 사라지므로 새로 켤 때마다 다시 실행.
```bash
hf download Qwen/Qwen3-0.6B
hf download Qwen/Qwen3.5-0.8B
pyc tools_fetch.py   # 토크나이저 파일·TinyStories-Korean 샘플
```

## 3. 실행 순서
```bash
pyc ex00_env_check.py            # HF_HUB_CACHE > HF_HOME/hub > ~/.cache 순으로 모델 확인
mkdir -p results
pyc ex01_model_load.py --out results/ex01.json
# M1 실습 2·3 (CPU로 충분)
pyc ex21_bpe_train.py --corpus data/ex21_corpus_ko.txt --merges 300
pyc ex21_bpe_train.py --corpus data/ex21_corpus_en.txt --merges 300
pyc ex22_token_cost.py --text data/tinystories_ko_sample.txt --n-lines 2000
# M2 실습 1·2·3 (GPU 권장)
pyc ex31_attention.py                       # CPU면 --device cpu --max-T 1024
pyc ex32_mini_gpt.py --steps 1500 --out results/ex32.json
pyc ex33_mask_ablation.py --steps 1500 --out results/ex33.json
```

| 순서 | 파일 | 대응 슬라이드 | 산출물 |
|---|---|---|---|
| 0 | ex00_env_check.py | M1 실습 1 환경 점검 | (화면 출력) |
| 1 | ex01_model_load.py | M1 실습 1 모델 로드 | results/ex01.json |
| 2 | ex21_bpe_train.py | M1 실습 2 BPE 토크나이저 직접 학습 | results/ex21_bpe.json (ko·en 누적) |
| 3 | ex22_token_cost.py | M1 실습 3 모델별 한국어 토큰 수·비용 | results/ex22_tokens.json · png |
| 4 | ex31_attention.py | M2 실습 1 Attention·인과 마스크 직접 구현 | results/ex31_attention.json |
| 5 | ex32_mini_gpt.py | M2 실습 2 미니 GPT 조립·학습 | results/ex32.json · ex32_loss.png |
| 6 | ex33_mask_ablation.py | M2 실습 3 인과 마스크 제거 비교 | results/ex33.json · ex33_compare.png |

- ex22는 `tools_fetch.py`로 받은 토크나이저만 사용(없는 것은 `[안내]` 후 건너뜀)
- ex32 기본 설정: T=64 · C=128 · H=4 · L=4 · d_ff=512(SwiGLU), 문자 단위 학습
- ex33은 causal=True · causal=False · y=x(안 밀림) 세 설정을 같은 seed로 학습해 한 그림에 겹침

## 4. 데이터
| 경로 | 내용 |
|---|---|
| data/ex21_corpus_ko.txt · ex21_corpus_en.txt | BPE 학습용 한·영 말뭉치 |
| data/tinystories_ko_sample.txt | TinyStories-Korean 샘플 (`tools_fetch.py`로 갱신) |
| data/additional/ | 세종 25년 월별·전체 텍스트 (추가 말뭉치, `--corpus`·`--text` 인자로 지정해 사용) |

## 5. 수업 종료 · 다음 수업
- 0.6B~0.8B bf16 모델은 2GB 미만 → 24GB 이상 GPU에서 여유
- 코드·결과: `/workspace/ax_courses`(글로벌 볼륨)에 남음 · 별도 저장 불필요
- venv·`pyc`·모델: Pod를 끄면 사라짐 → 다음 수업은 1·2절부터 다시 실행
- 내 PC로 받기: VS Code 탐색기에서 파일 우클릭 → Download

## 6. 복습 포인트

### ex32 미니 GPT
- 구조 한 줄: 토큰 임베딩 + 위치 임베딩 → 블록 L개 → 마지막 norm → lm_head → 다음 글자 확률
- 블록 = 잔차 두 번
  - `x = x + attn(norm(x))` · `x = x + ffn(norm(x))`
  - 잔차 덕분에 층을 쌓아도 신호, 기울기가 안 끊김
- 학습 데이터는 **한 칸 밀린 정답**: 입력 `x = 글[i : i+T]`, 정답 `y = 글[i+1 : i+T+1]`
- 손실은 CE(교차 엔트로피). 시작값은 대략 `ln V`(V개 중 찍기) → 이보다 내려가야 배우는 중
- 생성할 때는 `model.eval()` + 최근 T개(`idx[:, -T:]`)만 넣음 (위치 임베딩 길이가 T라서)
- 설정: T=64 · C=128 · H=4 · L=4 · d_ff=512(SwiGLU), 문자 단위

### ex33 인과 마스크 제거 실험
- 통제 실험: 마스크만 바꾸고 데이터 · seed · 설정 · 스텝은 똑같이

| 설정 | 학습 loss | 생성 결과 | 이유 |
|---|---|---|---|
| causal=True (정상) | 천천히 내려감 | 그럴듯한 문장 | 과거만 보고 다음 글자를 맞힘 |
| causal=False (마스크 없음) | 유독 낮음 | 붕괴 | 오른쪽(정답) 토큰을 베낌 → 생성 때는 오른쪽이 없음 (측정 조건 ≠ 생성 조건) |
| y=x (안 밀림) | 유독 낮음 | 붕괴 | 정답이 입력 그대로라 항등 함수를 배움. 누설 검사는 **통과**해서 더 헷갈림 |

- 교훈: **train loss가 유독 낮으면 정답 누설부터 의심**
- 누설 검사: 미래 입력 `x[:, 3:]`를 바꿨을 때 과거 출력 `logits[:, :3]`이 변하면 누설
- 그래프의 회색 점선 `ln V`가 찍기 수준 기준선
