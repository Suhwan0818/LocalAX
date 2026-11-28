# 03 추론 원리 · 양자화

GGUF 모델을 **llama-server로 직접 띄워 보고**, 프롬프트와 샘플러가 출력을 어떻게 바꾸는지, Dense와 MoE가 왜 속도가 다른지까지 재 보는 실습 폴더입니다.
이 폴더의 파일은 모두 `_sol.py`(정답 코드). 복습할 때는 docstring의 TODO 목록을 보고 해당 함수만 지우고 다시 짜 보면 됨.

- Pod 준비, 모델 다운로드, 24GB 이상 GPU 참고는 [README_LINUX.md](./README_LINUX.md)
- 파이썬 실행은 모두 `pyc 파일명`
- **GPU에는 한 번에 모델 하나만**. 서버가 떠 있으면 끄고 다음 실습

---

## 한눈에 보기

| 모듈 | 파일 | 한 줄 요약 |
|---|---|---|
| 준비 | ex00_env_check.py | GPU, llama.cpp, 모델 3개, 디스크 점검 |
| M3 | ex01_llama_server_sol.py | llama-server로 GGUF 구동, 챗 템플릿 확인, TTFT · TPS 직접 측정 |
| M3 | ex01b_prompt_sol.py | 프롬프트만 바꿔 보기: few-shot · 규칙, 역할 + 명세, CoT |
| M3 | ex02_sampler_sol.py | temperature · top-k · top-p · min-p 직접 구현, 재현성 |
| M3 | ex03_dense_vs_moe_sol.py | Dense 4B vs MoE 35B-A3B: 예측 먼저, 측정으로 대조 |

---

## 실행 순서

```bash
bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh   # Pod를 켤 때마다 (llama.cpp 빌드 포함)
pyc tools_fetch.py                                         # 모델 3개
pyc ex00_env_check.py                                      # "PASS": true 확인

pyc ex01_llama_server_sol.py
pyc ex01b_prompt_sol.py --dry-run     # 서버 없이 프롬프트, 문항만
pyc ex01b_prompt_sol.py
pyc ex02_sampler_sol.py
pyc ex03_dense_vs_moe_sol.py --dry-run   # 모델, GPU 없이 예측표만
pyc ex03_dense_vs_moe_sol.py
```

결과는 모두 `results/`.

---

## 복습 포인트

### ex01 llama-server

- GGUF 파일 하나 = 가중치 + 토크나이저 + 챗 템플릿 + 메타데이터 (`/props`로 확인)
- 모델은 messages 배열을 그대로 보는 게 아니라 **챗 템플릿이 바꾼 문자열 하나**를 봄 (`/apply-template`로 확인)
- 추론 지표

| 지표 | 뜻 | 재는 법 |
|---|---|---|
| TTFT | 요청 → 첫 토큰 | 스트리밍 첫 조각 시각 − 보낸 시각 |
| TPS(디코드) | 초당 생성 토큰 | (조각 수 − 1) ÷ (마지막 조각 − 첫 조각) |
| E2E | 요청 → 마지막 토큰 | 마지막 조각 시각 − 보낸 시각 |

- 두 번째 호출이 더 빠른 이유: 앞부분 KV를 재사용(cached_tokens)해서 프리필이 짧아짐 → 4회차 프리픽스 캐시로 이어짐

### ex01b 프롬프트 설계

- 같은 모델, 같은 디코딩 설정에서 **프롬프트만** 바꿔 정확도와 토큰 비용을 같이 봄
- 예시(few-shot) vs 규칙: 사내 규칙을 알아야 맞히는 경계 문항은 예시만으로는 잘 안 됨 → 규칙을 명시해야 함
- 역할 + 명세 체크리스트 → 형식 준수율 올라가고 재시도 줄어듦
- CoT: 단계 추론 문제는 정확도가 오르지만 completion 토큰이 몇 배로 늘어남 → 비용도 같이 볼 것

### ex02 샘플러

- 모델 출력은 '다음 토큰 확률분포'일 뿐, 어떤 토큰을 고를지는 디코딩 전략이 정함

| 필터 | 규칙 |
|---|---|
| top-k | 상위 k개 밖은 -inf |
| top-p | 확률 큰 순으로 누적해서 처음 p 이상이 되는 칸까지만 남김 |
| min-p | 1위 확률 × min_p 미만은 -inf (분포 모양에 따라 후보 수가 알아서 바뀜) |
| temperature | logits ÷ T. T < 1이면 뾰족, T > 1이면 평평 |

- 순서: greedy면 바로 argmax / 아니면 필터 체인 → temperature → 추첨
- 재현성: seed를 고정하면 같은 출력. 배치 구성, 하드웨어, 커널이 바뀌면 깨질 수 있음

### ex03 Dense vs MoE

- 디코드는 **메모리 대역폭**이 병목 → 상한 TPS = 대역폭 ÷ 토큰당 읽는 바이트
  - Dense: 토큰당 읽는 바이트 ≈ 파일 크기 → 4090(1,008 GB/s) ÷ 2.74 GB ≈ 368 tok/s
  - MoE: 활성 파라미터만 읽음 → 파일 크기 × (활성 3B ÷ 전체 35B) ≈ 1.1 GB → 상한이 훨씬 높음
- 그래서 MoE는 **VRAM은 전체 크기만큼 먹지만, 속도는 활성 파라미터가 정함**
- 달성률 = 실측 tg128 ÷ 상한. 예측을 먼저 적고 측정으로 대조하는 습관
- OOM 나면: 모델 크기 → KV(ctx 길이) → 다른 프로세스 순서로 의심

---

## 막혔을 때 메모

- llama.cpp 빌드가 오래 걸림 → 처음 한 번만 수십 분, 다음 Pod부터는 풀기만 (README_LINUX 1절)
- `--dry-run`이 있는 실습은 서버, GPU 없이 먼저 돌려서 로직부터 확인
- 서버 포트가 이미 쓰는 중 → 이전 실습의 llama-server가 남아 있는지 확인
