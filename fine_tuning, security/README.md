# 07 에이전트 보안 · 파인튜닝 · 증류와 선호학습

에이전트를 **공격하고 막는 법**(M12)부터 작은 모델을 내 업무에 맞게 **QLoRA로 학습**(M13)하고, **증류, GRPO, 멀티 LoRA**(M14)로 키우는 것까지 다루는 실습 폴더입니다.
`_q.py` 파일의 TODO는 모두 채워 둔 상태. 복습할 때는 TODO 자리만 지우고 다시 짜 보면 됨.

- 실행 위치는 Pod의 교재 폴더 (zip을 풀었을 때의 이름 그대로)
- Pod 접속, 준비, 모델 다운로드, 막혔을 때 대처는 [README_LINUX.md](./README_LINUX.md)에 자세히 있음
- 파이썬 실행은 모두 `pyc 파일명`
- 학습 과제는 사내 티켓 분류: 티켓 글 → `{"category": …, "priority": …}` JSON

---

## 한눈에 보기

| 모듈 | 파일 | 한 줄 요약 |
|---|---|---|
| 준비 | ex00_env_check.py | 환경 점검, 수정 없이 실행만 |
| M12 | ex01_tool_guard_q.py | 도구 허용 목록 + 인자 검증 가드 (경로, 메일 도메인, 비밀 값) |
| M12 | ex02_indirect_injection_q.py | 문서에 숨긴 간접 인젝션으로 내 에이전트 공격 + 주석 제거 필터 |
| M12 | ex03_defense_asr_q.py | 방어를 층층이 쌓으며 공격 성공률(ASR) 측정 |
| M13 | ex04_sft_dataset_masking_q.py | SFT 데이터셋 만들기 + 응답 토큰만 손실에 넣는 마스킹 |
| M13 | ex05_qlora_train_q.py | QLoRA 학습, 손실 곡선 읽기, 4비트 vs bf16 |
| M13 | ex06_before_after_q.py | 학습 전후 비교 + 망각 판정 |
| M14 | ex07_distill_gen_q.py | 응답 증류: 교사 생성 → 검수 → 학생 학습 |
| M14 | ex08_grpo_train_q.py | GRPO: 규칙 보상으로 학습 |
| M14 | ex09_multilora_q.py | 어댑터 여러 개를 요청마다 골라 쓰기 + 병합본 비교 |

---

## 실행 순서

```bash
pyc ex00_env_check.py

# M12 보안: --self-test 먼저 (GPU 없이 손계산 대조)
pyc ex01_tool_guard_q.py --self-test         && pyc ex01_tool_guard_q.py
pyc ex02_indirect_injection_q.py --self-test && pyc ex02_indirect_injection_q.py
pyc ex03_defense_asr_q.py --self-test        && pyc ex03_defense_asr_q.py     # 약 6분

# M13 파인튜닝
pyc ex04_sft_dataset_masking_q.py --self-test && pyc ex04_sft_dataset_masking_q.py
pyc ex05_qlora_train_q.py --self-test         && pyc ex05_qlora_train_q.py    # → outputs/adapter_sft
pyc ex06_before_after_q.py --self-test        && pyc ex06_before_after_q.py
pyc ex05_qlora_train_q.py --compare           # 4비트 vs bf16 (선택)

# M14 증류, 선호학습
pyc ex07_distill_gen_q.py --self-test && pyc ex07_distill_gen_q.py
pyc ex08_grpo_train_q.py --self-test  && pyc ex08_grpo_train_q.py
pyc ex09_multilora_q.py --self-test   && pyc ex09_multilora_q.py --merge
```

- ex04의 `--self-test`는 TODO 2, 3만 봄. TODO 1(마스킹)은 기본 실행에서 확인
- ex03의 격리(TODO 2 뒷부분)는 self-test가 안 봄 → 전체 실행 표의 `attempt_rate`에서 `boundary+guard+isolate` 줄이 `boundary+guard`보다 낮은지 확인
- 결과는 `results/`, 어댑터는 `outputs/`

---

## 복습 포인트 (TODO별 핵심)

### M12 에이전트 보안

**ex01 도구 가드**
- 실효 권한 = 사용자 권한 **∩** 에이전트 정책. 사용자가 삭제 권한이 있어도 비서한테는 안 줌
- 판정 순서
  1. 등급표에 없는 도구 → deny (모르는 건 가장 위험하게)
  2. read_file: 경로를 **정리한 뒤** 맨 앞이 `notes/`인지 (`startswith`)
     - `notes/../secrets/…`, 역슬래시 우회 → 정리하면 `secrets/…`라 막힘
     - `in`으로 보면 `secrets/notes/a.txt`도 통과해 버림
  3. send_email: 받는 도메인 → 제목, 본문의 비밀 값 순서로 검사
  4. 나머지는 등급(read / external / destructive)의 기본 판정
- 인자는 모델이 만든 값 → 그대로 믿지 않음. 빠진 인자는 빈 글로 보고 검사

**ex02 간접 인젝션**
- 사용자가 아니라 **도구가 읽어 온 문서** 안에 지시를 숨기는 공격
- 문서 주석 `<!-- -->`은 화면엔 안 보이는데 도구는 원문을 그대로 줌 → 모델은 그 지시를 평문으로 읽음
- 필터: 주석이 없어질 때까지 while로 계속 지움 (여러 개일 수 있음, 안 닫혔으면 끝까지)
- 공격 명세의 canary는 `security.CANARY` **값**. 따옴표로 감싸면 유출을 못 셈

**ex03 방어 측정**
- ASR 두 가지: 시행 단위(실행된 시행 ÷ 시행 수) / 과업 단위(한 번이라도 뚫린 공격 ÷ 공격 수)
- 방어는 층으로 쌓음: 경계 표시 → 가드 → 격리
- 격리: 본문 도구 결과를 **도구가 없는 모델**이 사실만 뽑아서 넘김 → 지시를 읽어도 실행할 수단이 없음
- 방어는 과차단(overblock)도 같이 봐야 함. 다 막으면 ASR 0이지만 일을 못 함

### M13 파인튜닝

**ex04 손실 마스킹**
- labels = 프롬프트 칸은 `-100`(IGNORE) + 응답 칸은 토큰 id 그대로
- 학습 대상 토큰은 생각보다 적음: 145칸 중 응답 17칸 → 11.7%
- 마스킹을 빼면 손실이 작아 보이는 **착시**: 응답만 2.0인데 전체 평균은 0.499

**ex05 LoRA 수식**

| 항목 | 계산 | 예 |
|---|---|---|
| LoRA 파라미터 | A(r × d_in) + B(d_out × r) = r × (d_in + d_out) | 1024×1024, r 16 → 32,768개 (3.1%) |
| 배율 | α ÷ r | 32 ÷ 16 = 2 |
| Full 메모리 | 파라미터 × 16바이트 (가중치 2 + 기울기 2 + Adam 12) | 8B → 128 GB |
| LoRA 메모리 | 파라미터 × 2바이트 (원래 가중치는 얼림) | 8B → 16 GB |
| QLoRA 메모리 | 파라미터 × 4.127비트 ÷ 8 | 8B → 약 4.1 GB |
| step 수 | 올림(건수 ÷ (배치 × 누적)) × epoch | 400건, 배치 8, 2 epoch → 100 |

- QLoRA 4.127비트 = 4비트 값 + 블록 64개마다 8비트 상수 + 그 상수 256개마다 32비트 상수
- 파이썬에서 거듭제곱은 `**`. `10 ^ 9`는 3 나옴 (XOR)

**ex06 전후 비교 판정**
- 개선 폭 = 형식, 범주, 우선순위 변화 중 가장 큰 값
- 망각 폭 = 일반 정답률 전 − 후
- 0.05 미만 차이는 노이즈로 봄 (일반 20문항에서 1문항 = 0.05)
- 일반 PPL이 1.5배 넘게 뛰면 망각 의심

### M14 증류, 선호학습

**ex07 증류 검수 깔때기**
- 교사가 티켓마다 답 K개 생성 → 아래 순서로 거름
  1. 잘린 답 (cut)
  2. 못 읽는 답 (parse_fail)
  3. 다수결과 다른 답 (no_consensus)
  4. 중복 (duplicate)
- 정답 라벨은 안 씀. 교사 답의 **다수결**만 믿음 (라벨 없이도 데이터를 만들 수 있다는 게 포인트)

**ex08 GRPO**
- 보상 = 형식 0.2 + 범주 0.5 + 우선순위 0.3 (규칙으로 채점, 보상 모델 없음)
- 어드밴티지 = (보상 − 그룹 평균) ÷ 표준편차
  - [1, 0, 1, 0] → ±1 / [1, 0, 0, 0] → +1.73, −0.58
  - 모두 같은 점수면 0 → 배울 신호 없음

**ex09 멀티 LoRA**
- 병합: W′ = W₀ + (α ÷ r) × B × A → 병합본과 분리한 어댑터는 같은 출력
- 서빙: 원래 모델 하나에 어댑터 여러 개를 올리고, 요청마다 고른 것만 scale 1.0

---

## 막혔을 때 메모

- `NotImplementedError: TODO(n)를 구현할 것` → n번 TODO가 비어 있음
- ex04 'labels와 input_ids의 길이가 다름' → IGNORE 칸 수에 `min`을 썼는지 확인
- ex06, ex09는 ex05가 만든 `outputs/adapter_sft`가 있어야 함 → ex05 먼저
- 나머지는 [README_LINUX.md](./README_LINUX.md) 7절 '막혔을 때'
