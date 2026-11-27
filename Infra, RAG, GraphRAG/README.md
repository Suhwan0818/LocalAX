# 05 서빙 인프라 · RAG 심화 · GraphRAG

로컬 LLM을 **실제로 서비스에 올리는 방법**(M6)부터 **검색을 붙여 답을 근거 있게 만드는 방법**(M7, M8)까지 다루는 실습 폴더입니다.
`_q.py` 파일의 TODO는 모두 채워 둔 상태. 복습할 때는 TODO 자리만 지우고 다시 짜 보면 됨.

- Pod에서는 교재 zip을 풀면 폴더 이름이 `week5` → 실행 위치는 `/workspace/ax_courses/week5`
- Pod 접속, 준비, 모델 다운로드, 막혔을 때 대처는 [README_LINUX.md](./README_LINUX.md)에 자세히 있음
- 파이썬 실행은 모두 `pyc 파일명` (공용 venv의 python 단축 명령)

---

## 한눈에 보기

| 모듈 | 파일 | 한 줄 요약 | GPU |
|---|---|---|---|
| 준비 | ex00_env_check.py | 환경 점검, 수정 없이 실행만 | - |
| M6 | ex01_container_check_q.py | compose 배포 파일이 운영 규칙 8개를 지키는지 코드로 검사 | X |
| M6 | ex02_fastapi_stream_q.py | FastAPI 게이트웨이: 폴백 · 동시성 상한(429) · 로그 · 지표 | 자가 점검 X |
| M6 | ex03_offline_bundle_q.py | 폐쇄망 반입: 휠 묶음 + SHA256 해시로 변조 탐지 | X |
| M7 | ex04_index_golden_q.py | 골든셋 검증 + 청킹 전략 5종 비교(recall@3) | O |
| M7 | ex05_recall_ladder_q.py | 검색 사다리 6단: dense → BM25 → hybrid(RRF) → rerank | O |
| M7 | ex06_cited_rag_q.py | 인용 RAG: 인용 검사 + 오답을 검색 실패 / 생성 실패로 나누기 | O |
| M8 | ex07_kg_build_q.py | 지식 그래프 구축: 엔티티 정규화 · 동일 개체 병합 · 커뮤니티 | `--prebuilt`는 X |
| M8 | ex08_lightrag_q.py | (선택) LightRAG로 같은 코퍼스 구축, 모드 4개 비교 | O |
| M8 | ex09_multihop_compare_q.py | vector / local / global / mix 4가지 검색 정답률 비교 | O |
| M8 | ex10_router_q.py | 질문 유형을 보고 경로를 고르는 라우터 | O |

---

## 실행 순서

```bash
pyc ex00_env_check.py

# M6 서빙 인프라
pyc ex01_container_check_q.py
pyc ex02_fastapi_stream_q.py            # 자가 점검(가짜 업스트림)
pyc ex02_fastapi_stream_q.py --real     # 자가 점검이 [PASS]가 된 뒤에
pyc ex03_offline_bundle_q.py            # 인터넷 필요

# M7 RAG 심화: --self-test 먼저(GPU 없이 손계산 대조)
pyc ex04_index_golden_q.py --self-test && pyc ex04_index_golden_q.py
pyc ex05_recall_ladder_q.py --self-test && pyc ex05_recall_ladder_q.py
pyc ex06_cited_rag_q.py --self-test && pyc ex06_cited_rag_q.py

# M8 GraphRAG
pyc ex07_kg_build_q.py --prebuilt
pyc ex09_multihop_compare_q.py
pyc ex10_router_q.py                    # 반드시 ex09 다음에 (ex09 결과를 다시 씀)
```

ex08(선택)은 lightrag 설치가 먼저.
```bash
AXLAB_UV_GROUPS=lightrag bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh --no-llama
pyc ex08_lightrag_q.py
```

결과는 모두 `results/`에 json, png로 남음.

---

## 복습 포인트 (TODO별 핵심)

### M6 서빙 인프라

**ex01 배포 파일 검사**
- 이미지 태그: `:`가 없거나 `:latest`면 실패. 태그가 없으면 latest로 받아지고, latest는 받을 때마다 바뀔 수 있음 → 재현, 롤백 불가
- 포트: `127.0.0.1:`로 시작하지 않으면 실패. `8000:8000`처럼 주소를 안 적으면 0.0.0.0(모든 주소)에 열림 → 게이트웨이를 건너뛰고 엔진에 바로 붙을 수 있음
- compose → docker run: `environment`→`-e` · `volumes`→`-v` · `ports`→`-p` · 이미지 · 그 뒤에 엔진 옵션(`command`)

**ex02 게이트웨이** (요청 하나의 흐름)
1. `take_slot`: 세마포어 `acquire(timeout=...)`. 못 얻으면 429 + `Retry-After`. 대기열을 무한히 두지 않는 게 포인트
2. `open_with_fallback`: 업스트림을 차례로 열어서 첫 토큰이 온 첫 업스트림을 씀. 두 번째부터 쓰면 폴백 수 +1, 모두 실패하면 503
3. `finish_request`: 응답을 다 보낸 뒤(BackgroundTask) 스트림 닫기 → **자리 반납** → 지표 → 로그
   - 반납을 빠뜨리면 자리가 계속 줄어서 결국 모든 요청이 429

**ex03 오프라인 반입**
- 해시는 1 MiB씩 나눠 읽어서 `update` → 수 GB 모델도 메모리 1 MiB만 씀
- 폐쇄망 설치: `uv pip install --offline --no-index --find-links <휠 폴더> -r <잠금 목록>`
- 대조: 해시가 다르거나 **파일이 없어도** 불일치로 셈

### M7 RAG 심화

| 지표 | 계산 | 예 |
|---|---|---|
| recall@k | 상위 k 안의 정답 문서 수 ÷ 정답 문서 수 | 정답 [D19, D10], 상위 3 [D19, D05, D22] → 0.5 |
| RR | 1 ÷ 처음 만난 정답의 순위 (없으면 0) | 2위 → 0.5 |
| MRR | RR의 평균 | (0.5 + 1.0 + 0) ÷ 3 = 0.5 |
| RRF | 검색기마다 1 ÷ (c + 순위)를 더함, c = 60 | A가 dense 1위, BM25 3위 → 1/61 + 1/63 |

- **ex04** 골든셋 검증: 띄어쓰기를 지우고 정답 문자열이 정답 문서 본문, 제목에 있는지 확인. 무답(no_answer) 문항이 섞여 있어야 거절 능력도 잴 수 있음
- **ex05** RRF는 점수가 아니라 **순위만** 씀 → 점수 단위가 다른 dense, BM25도 합칠 수 있음. 부품 번호 같은 code 질문은 BM25, hybrid가 dense보다 강함
- **ex06** 인용 RAG
  - 프롬프트: 청크마다 `[청크ID] 본문` 한 줄 → `컨텍스트: … 질문: … JSON:`
  - 인용 유효: 인용이 1개 이상이고 모두 넣어 준 ID. 넣어 준 적 없는 ID = 인용 환각
  - 인용 지지: 인용한 청크 중 하나라도 정답 문서의 청크
  - 오답 분리: 정답 문서가 컨텍스트에 **있었는데** 틀림 → 생성 실패(프롬프트, 모델 쪽) / **없었음** → 검색 실패(청킹, 검색, 리랭커 쪽)

### M8 GraphRAG

- **ex07** 동일 개체 병합
  - `norm_key`: 공백 제거 → 끝의 조사 하나 제거 → 끝의 '프로젝트' 제거 → 소문자 (`"아틀라스 프로젝트"` → `"아틀라스"`)
  - `resolve`: 긴 이름부터 그룹에 넣음 → 그룹의 첫 이름이 대표명. 키가 같거나, 키가 4글자 이상이고 유사도 90 이상이면 같은 개체
- **ex08** LightRAG에 내 LLM 붙이기: 메시지는 system → 이전 대화 → 이번 질문 순서. 모드 naive / local / global / hybrid 정답률 비교
- **ex09** 검색 방식 비교
  - 엔티티 연결: 질문 안에 키가 들어 있는 노드를 시드로. 긴 이름부터 보고, 이미 고른 이름 안에 든 짧은 이름은 뺌
  - local: 시드에서 이웃을 따라가며(최대 3홉) 트리플과 근거 문서를 모음 → 멀티홉 질문에 강함
  - global: 커뮤니티 요약마다 부분 답(map) → '없음'을 뺀 부분 답 합치기(reduce). 질문당 호출 수 = K + 1
- **ex10** 라우터
  - 규칙: 나열 키워드(모두, 전부, 나열 …) → global / 관계어 연쇄 → multi_hop / 나머지 → single
  - 경로: single → vector, multi_hop → local, global → global
  - 결론: 질문 유형에 맞게 보내면 정답률은 올라가고, '항상 global'보다 호출 수는 적음

---

## 막혔을 때 메모

- `NotImplementedError: TODO(n)를 구현할 것` → n번 TODO가 비어 있음(정상 동작)
- ex02 자가 점검에서 서버 쪽 Traceback이 먼저 찍히면 → 마지막 줄의 TODO 번호부터 확인
- ex03, ex08 작업 폴더는 Pod에서 `/root/...`에 만듦. `/workspace` 볼륨에서는 권한 변경, 이름 바꾸기가 안 돼서 실패하기 때문
- ex08이 `No module named 'lightrag'` → 위의 lightrag 설치 명령을 다시 실행
- 나머지는 [README_LINUX.md](./README_LINUX.md) 6절 '막혔을 때'
