"""ex05 양자화 레벨별 GGUF 생성 + KLD, 속도, VRAM 측정 (M4 실습 1, 2)

학습 목표
- 실습 1: Qwen3.5-0.8B → F16 GGUF → Q8_0, Q6_K, Q4_K_M, Q3_K_M + imatrix 적용 IQ3_XXS (변형 6종)
          파일 크기, bpw(= 파일 바이트 × 8 ÷ 파라미터 수)를 표로 기록, gguf_dump로 혼합 레시피 확인
- 실습 2: 같은 조건에서 측정
          ① llama-perplexity KLD(Mean, 99%, 99.9%, Same top p)
          ② llama-bench pp512, tg128
          ③ llama-server VRAM 전후 차
          ④ 한국어 5문항 T=0(체감 채점용, 판정용 아님)
- 결과 표 + KLD vs 크기 산점도, 무릎점(평균 KLD가 한 단계에 0.05 이상 뛰기 직전 변형) 표시

구현한 곳 6군데 (F16 변환, 속도, VRAM, 한국어 5문항, 그림, 검증은 원래 제공)
- (1) kld: 칸별 벌점 P × ln(P ÷ Q)의 합
- (2) count_flips: Q8_0 대비 정오가 바뀐 문항 수
- (3) build: llama-quantize 4종, imatrix 수집, imatrix 적용 IQ3_XXS
- (4a) measure: F16 기준 logits 저장
- (4b) measure: 변형별 KLD 측정
- (5) find_knee: 무릎점(평균 KLD가 0.05 이상 뛰기 직전 변형)
- --self-test는 (1), (2), (5)만 씀 → GPU 없이 손계산과 먼저 대조

- 기호
  P: 원본 F16의 확률 분포
  Q: 양자화 모델의 확률 분포
  ln: 자연로그
  eps: 0으로 나누기를 막는 작은 수
  KLD: KL 발산(원본 대비 분포 차이, 같으면 0)
  PPL: 혼란도
  logits: softmax 전 점수
  F16: 16bit 원본
  Q8_0, Q6_K, Q4_K_M, Q3_K_M: GGUF 8, 6, 4, 3bit 양자화 타입
  IQ3_XXS: 3bit급 코드북 양자화
  imatrix: 중요도 행렬
  -im: imatrix 적용본
  q08: Qwen3.5-0.8B 접두어
  bpw: 가중치 하나당 비트 수
  GB: 10^9바이트
  VRAM: GPU 메모리
  MiB: 2^20바이트
  pp512: 프롬프트 512토큰 처리 속도(토큰/초)
  tg128: 128토큰 생성 속도(토큰/초)
  T=0: temperature 0
  flips: 기준(Q8_0)과 정오가 바뀐 문항 수
  O, X: 정답, 오답
  NaN: 값이 없다는 표시
  -c 512: 청크 길이(토큰)
  --chunks: 청크 수
  -ngl 99: 전 층 GPU 적재
  rows: 표(행 dict의 리스트)

단계(--stage): build → measure → plot (기본 all). 비싼 단계 산출물은 작업 폴더(RunPod: /root/work), results/에 캐시
실행: pyc ex05_quant_kld_q.py
      pyc ex05_quant_kld_q.py --self-test   # GPU 없이: KLD 손계산 검증 + 그림 경로
      --chunks 20 : KLD 측정 청크 수 축소(빠른 확인용, 기본 100)
      --stage build : GGUF 6종 생성까지
      --stage measure : 측정 → 표 → 그림
      --stage plot : 저장된 표로 그림만
산출: results/ex05_quant_table.csv, results/ex05_kld_vs_size.png
      (--self-test: results/ex05_kld_vs_size_selftest.png)
"""

import argparse
import math
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import requests
# 모델 캐시는 컨테이너 디스크(/root/hf)에 둠: 받는 곳(tools_fetch)과 읽는 곳(실습)이 같은 폴더를 보게 함
# HF_HOME이 없거나 볼륨(/workspace) 아래면 /root/hf로 바꿈 (huggingface_hub를 불러오기 전에 정해야 함)
if os.name == "posix" and os.access("/root", os.W_OK):   # RunPod(root 계정)일 때만
    home_on_volume = os.environ.get("HF_HOME", "/workspace").startswith("/workspace")   # 없을 때도 바꿈
    hub_on_volume = os.environ.get("HF_HUB_CACHE", "").startswith("/workspace")
    if home_on_volume or hub_on_volume:
        os.environ["HF_HOME"] = os.environ.get("AXLAB_HF_HOME", "/root/hf")
        os.environ["HF_HUB_CACHE"] = os.path.join(os.environ["HF_HOME"], "hub")

from huggingface_hub import snapshot_download

import axlab_common as ax

matplotlib.use("Agg")   # 그림을 화면에 띄우지 않고 파일로만 저장(화면 없는 서버용)

PREFIX = "q08"                                   # GGUF 파일 이름 앞머리(q08: Qwen3.5-0.8B)
QUANTS = ["Q8_0", "Q6_K", "Q4_K_M", "Q3_K_M"]    # imatrix 없이 만드는 양자화 4종
IM_QUANTS = ["IQ3_XXS"]                          # imatrix를 적용해 만드는 양자화(imatrix는 F16에서 수집)
VARIANTS = ["F16"]                               # 측정할 변형 6종 = 표의 행 순서
for quant in QUANTS:
    VARIANTS.append(quant)
for quant in IM_QUANTS:                          # imatrix 적용본은 이름 뒤에 -im
    VARIANTS.append(f"{quant}-im")
PORT = 9550                                      # llama-server 포트(실습 포트는 9500~9600 범위)
COLUMNS = [                                      # 표의 열 순서(csv에 이 순서로 저장)
    "type", "gb", "bpw", "kld_mean", "kld_99", "same_top_p", "kld_999",
    "pp512", "tg128", "vram_mib", "ko5", "ko5_score", "flips_vs_q8",
]
# 열 풀이
#   type: 변형 이름
#   gb: 파일 크기(GB)
#   bpw: 가중치당 비트 수
#   kld_mean: 평균 KLD
#   kld_99, kld_999: 상위 1%, 0.1% 꼬리 KLD
#   same_top_p: 1등 토큰 일치율(%)
#   pp512, tg128: 속도(토큰/초)
#   vram_mib: 서버를 띄우며 늘어난 VRAM(MiB)
#   ko5: 5문항 정오(O, X)
#   ko5_score: 정답 수
#   flips_vs_q8: Q8_0 대비 정오가 바뀐 문항 수
GOLDEN = [  # 한국어 5문항 T=0 — 답에 키워드가 들어 있으면 정답(체감 채점)
    {"question": "대한민국의 수도는 어디인가? 한 단어로.", "keywords": ["서울"]},
    {"question": "물의 화학식은? 기호만.", "keywords": ["H2O", "H₂O"]},
    {"question": "1부터 10까지의 합은? 숫자만.", "keywords": ["55"]},
    {"question": "세종대왕이 만든 문자의 이름은? 한 단어로.", "keywords": ["한글", "훈민정음"]},
    {"question": "빛의 삼원색 중 빨강, 초록이 아닌 하나는? 한 단어로.", "keywords": ["파랑", "파란", "청"]},
]


# ---------- 공통: KLD ----------
def kld(p, q, eps=10 ** -10):
    """KLD = 칸별 벌점 P × ln(P ÷ Q)의 합.

    입력
      p: 원본 확률 리스트
      q: 양자화 모델 확률 리스트(칸 수 같음)
      eps: 0으로 나누기, ln(0)을 막는 작은 수(10 ** -10 = 0.0000000001)
    반환: KLD(숫자 하나, 두 분포가 같으면 0)
    """
    # 예) p = [0.60, 0.20, 0.10, 0.06, 0.04], q = [0.60, 0.05, 0.25, 0.06, 0.04] → 약 0.186
    total = 0.0                     # 칸별 벌점을 모을 변수
    for i in range(len(p)):         # i = 칸 번호 0, 1, 2, …
        # P ÷ Q: 양자화 모델이 이 칸을 원본보다 얼마나 작게(또는 크게) 봤나
        # eps를 위아래에 더해 q[i]가 0이어도 0으로 나누기, ln(0)이 생기지 않게 함
        ratio = (p[i] + eps) / (q[i] + eps)
        # 칸별 벌점 = P × ln(P ÷ Q)   (math.log = 자연로그 ln)
        # 원본이 중요하게 본 칸(p가 큰 칸)일수록 벌점이 크게 반영됨
        # Q가 P보다 큰 칸은 ln < 0 → 음수 벌점(환급)이지만, 다 더하면 항상 0 이상
        penalty = p[i] * math.log(ratio)
        total = total + penalty
    return total                    # 벌점의 합 = KLD (두 분포가 같으면 ln(1) = 0 → 0)


# ---------- 공통: flips ----------
def count_flips(marks, ref):
    """flips = 기준(Q8_0)과 정오(O, X)가 다른 문항 수.

    입력
      marks: 변형의 문항별 정오 문자열(예: "OXOOO")
      ref: 기준 Q8_0의 정오 문자열(길이 같음)
    반환: 정오가 바뀐 문항 수(정수)
    """
    # 예) marks "OXOOO", ref "OOXOO" → 2번째, 3번째 문항이 서로 다름 → 2
    #     점수(O 개수)는 둘 다 4개로 같지만 "어떤 문제를 맞혔는지"는 바뀜 → 이걸 세는 게 flips
    count = 0
    for i in range(len(ref)):       # i = 문항 번호 0, 1, 2, …
        if marks[i] != ref[i]:      # 같은 문항인데 정오가 다르면 한 건
            count = count + 1
    return count


# ---------- --self-test: 손계산과 대조 (GPU 없이) ----------
def self_test():
    """kld, count_flips, find_knee를 손계산 예와 대조하고 그림 저장까지 확인.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    values = self_test_kld()
    self_test_tail(values["k1"], values["k2"], values["k3"])
    self_test_flips()
    self_test_knee()


def self_test_kld():
    """자체 검사 예는 다섯 칸: P와 양자화 분포 Q1, Q2, Q3의 KLD.

    입력: 없음
    반환: KLD 세 값을 담은 dict(k1, k2, k3) = KLD(P‖Q1), KLD(P‖Q2), KLD(P‖Q3)
    """
    P = [0.60, 0.20, 0.10, 0.06, 0.04]     # 원본: 서울 0.60, 수도 0.20, 도시 0.10, 나머지 두 칸
    # 수도 0.20 → 0.05
    # 도시 0.10 → 0.25 (정답 칸은 그대로)
    Q1 = [0.60, 0.05, 0.25, 0.06, 0.04]
    # 서울 0.60 → 0.55
    # 나머지 소폭 ↑ (순서 유지)
    Q2 = [0.55, 0.22, 0.11, 0.07, 0.05]
    Q3 = [0.30, 0.50, 0.10, 0.06, 0.04]    # 1등이 바뀐 예
    k1 = kld(P, Q1)
    k2 = kld(P, Q2)
    k3 = kld(P, Q3)
    # {k1:.3f} = k1을 소수 셋째 자리까지 표시 (.2f면 둘째 자리까지)
    line = f"KLD(P||Q1)={k1:.3f} (손계산 0.186)"
    line = line + f", KLD(P||Q2)={k2:.3f} (0.005)"
    line = line + f", KLD(P||Q3)={k3:.3f} (0.233)"
    print(line)
    reverse = kld(Q1, P)            # P와 Q의 자리를 바꾸면 값이 달라짐(비대칭)
    # PPL 비 = P(정답) ÷ Q(정답)
    # 정답 칸(서울) 하나만 봄
    ppl_ratio_1 = P[0] / Q1[0]
    ppl_ratio_2 = P[0] / Q2[0]
    line = f"비대칭 KLD(Q1||P)={reverse:.3f} (0.160)"
    line = line + f", PPL 비 Q1 {ppl_ratio_1:.2f}, Q2 {ppl_ratio_2:.2f}"
    print(line)
    # assert 조건, "메시지" = 조건이 거짓이면 메시지를 보여 주고 멈춤
    assert abs(k1 - 0.186) < 0.002, "KLD(P||Q1)이 손계산 값 0.186과 다름"
    assert abs(k2 - 0.005) < 0.001, "KLD(P||Q2)가 손계산 값 0.005와 다름"
    assert abs(k3 - 0.233) < 0.002, "KLD(P||Q3)이 손계산 값 0.233과 다름"
    assert kld(P, P) == 0, "같은 분포끼리의 KLD는 0이어야 함"
    assert abs(reverse - 0.160) < 0.002, "KLD(Q1||P)가 0.160과 다름"
    return {"k1": k1, "k2": k2, "k3": k3}


def self_test_tail(k1, k2, k3):
    """평균이 꼬리를 가리는 예: 위치 10곳의 평균, 최대, 두 위치의 평균.

    입력: k1, k2, k3: self_test_kld가 구한 KLD 세 값
    반환: 없음
    """
    # 위치 10곳
    #   3번: Q1 예
    #   7번: Q3 예
    #   나머지 8곳: 0.01 아래
    positions = [0.005, 0.004, k1, 0.006, 0.003, 0.004, k3, 0.005, 0.004, 0.006]
    total = 0.0
    worst = 0.0
    for value in positions:     # 위치마다 KLD를 더하고 가장 큰 값(꼬리)을 기억
        total = total + value
        if value > worst:
            worst = value
    mean10 = total / len(positions)     # Mean KLD = 위치별 KLD의 평균
    print(f"위치 10곳 평균 KLD={mean10:.3f} (손계산 0.046), 최대={worst:.3f} (0.233)")
    assert abs(mean10 - 0.046) < 0.001, "위치 10곳 평균이 손계산 값 0.046과 다름"
    assert abs(worst - 0.233) < 0.002, "위치 10곳 최대가 손계산 값 0.233과 다름"
    # 두 위치(Q1, Q2) 평균이 최악 위치 0.19를 가림
    mean2 = (k1 + k2) / 2
    print(f"두 위치 평균 KLD={mean2:.2f} (손계산 0.19 + 0.005 → 0.10)")
    assert abs(mean2 - 0.10) < 0.01, "두 위치 평균이 손계산 값 0.10과 다름"


def self_test_flips():
    """flips 예: Q8_0 기준 5문항 O, X.

    입력: 없음
    반환: 없음
    """
    ref = "OOXOO"                               # 기준 Q8_0: 4/5
    flips_q4 = count_flips("OXOOO", ref)        # Q4_K_M: 4/5 (점수는 같고 두 문항이 뒤바뀜)
    flips_q3 = count_flips("OXXOX", ref)        # Q3_K_M: 2/5
    line = f"flips Q4_K_M={flips_q4} (손계산 2건, 점수 같음)"
    line = line + f", Q3_K_M={flips_q3} (2건 + 점수 ↓)"
    print(line)
    assert flips_q4 == 2, "Q4_K_M 예의 flips는 2건이어야 함"
    assert flips_q3 == 2, "Q3_K_M 예의 flips는 2건이어야 함"


def self_test_knee():
    """LLaMA 3 8B 예시 표로 무릎점, 그림 저장 확인 (실측 아님).

    입력: 없음
    반환: 없음 (results/ex05_kld_vs_size_selftest.png 저장)
    """
    demo = [    # gb 칸은 LLaMA 3 8B 예시의 GiB 값
        {"type": "Q8_0", "gb": 7.95, "kld_mean": 0.0014},
        {"type": "Q6_K", "gb": 6.14, "kld_mean": 0.0043},
        {"type": "Q5_K_M", "gb": 5.33, "kld_mean": 0.0096},
        {"type": "Q4_K_M", "gb": 4.58, "kld_mean": 0.031},
        {"type": "Q3_K_M", "gb": 3.74, "kld_mean": 0.10},
        {"type": "Q2_K", "gb": 2.96, "kld_mean": 0.45},
    ]
    knee = find_knee(demo)
    print("LLaMA 3 8B 예시 무릎점:", knee, "(기대값: Q4_K_M)")
    assert knee == "Q4_K_M", "8B 표의 무릎점은 Q4_K_M이어야 함"
    out_path = os.path.join(ax.RESULTS, "ex05_kld_vs_size_selftest.png")
    plot(demo, out_path, "LLaMA 3 8B (llama.cpp README) - self-test")
    shown_path = os.path.relpath(out_path, ax.ROOT)     # 실습 폴더에서 본 경로(results/…)
    print(f"[SELF-TEST OK] → {shown_path}")


# ---------- 실습 1: 생성 ----------
def gguf(name):
    """변형 이름 → work 폴더 안의 GGUF 파일 경로.

    입력: name: 변형 이름(예: "f16", "Q4_K_M", "IQ3_XXS-im")
    반환: 파일 경로(문자열, 예: /root/work/q08-Q4_K_M.gguf)
    """
    return os.path.join(ax.WORK, f"{PREFIX}-{name}.gguf")


def convert_f16(f16):
    """HF 원본(safetensors)을 F16 GGUF로 변환 (제공).

    입력: f16: 만들 F16 GGUF 파일 경로
    반환: 없음
    """
    source = snapshot_download(ax.HF_BASE)      # 모델 캐시(HF_HOME)에 있는 원본 폴더 경로
    script = os.path.join(ax.llama_src(), "convert_hf_to_gguf.py")
    command = [
        sys.executable, script, source,         # sys.executable: 지금 실행 중인 파이썬
        "--outtype", "f16",
        "--no-mtp",     # Qwen3.5의 MTP 층(blk.24) 제외: imatrix가 이 층을 못 모아 IQ3_XXS 생성이 멈춤
        "--outfile", f16,
    ]
    ax.run(command, log_file=os.path.join(ax.LOGS, "ex05_convert.log"))


def build():
    """실습 1: F16 변환 → 양자화 4종 → imatrix 수집 → imatrix 적용 IQ3_XXS.

    입력: 없음
    반환: 없음 (work 폴더에 GGUF 6종 + imatrix.gguf, 이미 있는 파일은 다시 만들지 않음)
    """
    f16 = gguf("f16")
    if not os.path.exists(f16):     # F16 원본이 아직 없을 때만 변환
        convert_f16(f16)
    # 쓰는 도구
    #   ax.tool("이름"): llama.cpp 실행 파일 경로
    #   ax.run(명령 리스트): 그 명령을 실행 (명령 리스트 = 터미널 명령을 빈칸마다 끊어 담은 것)
    #   파일마다 "없을 때만" 만듦 → 다시 실행해도 처음부터 만들지 않아 시간이 절약됨

    # ① 양자화 4종 — 터미널: llama-quantize <F16> <출력> <타입>
    for quant in QUANTS:
        out_path = gguf(quant)                  # 예: work/q08-Q4_K_M.gguf
        if not os.path.exists(out_path):
            command = [ax.tool("llama-quantize"), f16, out_path, quant]
            ax.run(command)

    # ② imatrix(중요도 행렬) 수집 — 터미널: llama-imatrix -m <F16> -f <보정 텍스트> -ngl 99 -o <imatrix 파일>
    #    보정 텍스트를 모델에 읽혀 "어느 가중치가 중요한지" 통계를 모음
    #    반드시 원본 F16으로 모아야 함 (양자화본으로 모으면 이미 오차가 섞인 통계가 됨)
    imatrix = os.path.join(ax.WORK, "imatrix.gguf")
    if not os.path.exists(imatrix):
        calib = os.path.join(ax.DATA, "calib_en.txt")   # 보정 텍스트
        command = [ax.tool("llama-imatrix"), "-m", f16, "-f", calib, "-ngl", "99", "-o", imatrix]
        ax.run(command, log_file=os.path.join(ax.LOGS, "ex05_imatrix.log"))

    # ③ imatrix 적용 양자화 — 터미널: llama-quantize --imatrix <imatrix 파일> <F16> <출력> <타입>
    #    중요한 가중치는 더 정밀하게 남겨서, 3bit급인데도 품질 손실을 줄임
    for quant in IM_QUANTS:
        out_path = gguf(f"{quant}-im")          # VARIANTS의 "IQ3_XXS-im"과 같은 이름
        if not os.path.exists(out_path):
            command = [ax.tool("llama-quantize"), "--imatrix", imatrix, f16, out_path, quant]
            ax.run(command)
    show_recipe()


def count_tensor_types(output):
    """gguf_dump 출력에서 텐서 타입별 개수를 셈.

    입력: output: gguf_dump.py가 낸 글 전체
    반환: 타입 이름 → 개수를 담은 dict(개수가 많은 순서)
          예) {"Q4_K": 162, "F32": 133, "Q6_K": 25}
    """
    wanted = ["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "F16", "F32"]     # 셀 텐서 타입
    counts = {}
    lines = output.split("\n")
    for line in lines:
        words = line.split()            # 빈칸을 기준으로 단어 나누기
        for word in words:
            if word in wanted:          # 타입 이름과 똑같은 단어만 셈
                if word in counts:
                    counts[word] = counts[word] + 1
                else:
                    counts[word] = 1
    ordered = {}
    while len(ordered) < len(counts):   # 개수가 많은 타입부터 차례로 옮겨 담음
        top = ""
        for name in counts:             # dict를 for로 돌면 키(타입 이름)가 하나씩 나옴
            if name not in ordered:
                if top == "" or counts[name] > counts[top]:
                    top = name
        ordered[top] = counts[top]
    return ordered


def show_recipe():
    """혼합 레시피 확인: gguf_dump로 Q4_K_M 안의 텐서 타입별 개수를 출력 (Q6_K 텐서가 섞여 있음).

    입력: 없음
    반환: 없음 (gguf_dump.py가 없으면 건너뜀)
    """
    dump = os.path.join(ax.llama_src(), "gguf-py", "gguf", "scripts", "gguf_dump.py")
    if os.path.exists(dump):
        command = [sys.executable, dump, gguf("Q4_K_M")]
        output = ax.run(command)
        counts = count_tensor_types(output)
        print("Q4_K_M 텐서 타입 분포:", counts)


# ---------- 실습 2: 측정 ----------
def read_number(output, label):
    """출력 글에서 label이 있는 첫 줄을 찾아 label 바로 뒤의 숫자를 읽음.

    입력
      output: 프로그램이 낸 글 전체
      label: 찾을 말(예: "Mean KLD:")
    반환: 숫자(float), 그런 줄이 없으면 NaN
    예) 줄 "Mean    KLD:   0.001304 ±   0.000010", label "Mean KLD:" → 0.001304
    """
    lines = output.split("\n")
    for line in lines:
        words = line.split()                # 빈칸이 몇 개든 단어로 나눔
        text = " ".join(words)              # 단어 사이를 빈칸 하나로 다시 이음
        position = text.find(label)         # label이 시작하는 자리 (없으면 -1)
        if position == -1:
            continue
        rest = text[position + len(label):]     # 슬라이스 text[a:] = a번째 글자부터 끝까지
        rest_words = rest.split()
        if len(rest_words) > 0:
            return float(rest_words[0])     # label 바로 뒤 단어를 숫자로
    return math.nan                         # NaN: 값이 없다는 표시


def parse_kld(output):
    """llama-perplexity 출력에서 KLD 통계 네 줄의 숫자를 읽음.

    입력: output: llama-perplexity가 낸 글 전체
    반환: 네 값을 담은 dict(kld_mean, kld_99, same_top_p, kld_999), 줄이 없는 값은 NaN
    """
    values = {}
    values["kld_mean"] = read_number(output, "Mean KLD:")       # 평균 KLD → 순위, 무릎점
    values["kld_99"] = read_number(output, "99.0% KLD:")        # 상위 1% 꼬리
    values["same_top_p"] = read_number(output, "Same top p:")   # 1등 토큰 일치율(%)
    values["kld_999"] = read_number(output, "99.9% KLD:")       # 상위 0.1% 꼬리 (선정 절차의 꼬리 확인)
    return values


def measure_speed(path):
    """③ 속도: llama-bench로 프롬프트 처리 속도(pp512)와 생성 속도(tg128)를 잼.

    입력: path: GGUF 파일 경로
    반환: 두 속도를 담은 dict(pp512, tg128), 단위 토큰/초, 소수 첫째 자리까지
    """
    # -p 512: 프롬프트 512토큰
    # -n 128: 128토큰 생성
    command = [ax.tool("llama-bench"), "-m", path, "-p", "512", "-n", "128", "-ngl", "99",
               "-o", "json"]
    output = ax.run(command)
    results = ax.read_json_list(output)         # 출력에서 JSON 목록([ … ])만 꺼냄 → dict의 리스트
    speed = {"pp512": math.nan, "tg128": math.nan}
    for result in results:
        if "n_gen" in result and result["n_gen"] > 0:   # 생성 측정 행
            speed["tg128"] = round(result["avg_ts"], 1)
        else:                                           # 프롬프트 처리 측정 행
            speed["pp512"] = round(result["avg_ts"], 1)
    return speed


def ask(base_url, question):
    """llama-server에 질문 하나를 보내고 답을 받음 (T=0, 사고 모드 끔).

    입력
      base_url: 서버 주소(예: http://127.0.0.1:9550)
      question: 질문 문자열
    반환: 답 문자열 (내용이 없으면 빈 문자열)
    """
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": question}],
        "temperature": 0,                                       # T=0: 실행할 때마다 같은 답
        "max_tokens": 64,                                       # 답 길이 상한(토큰)
        "chat_template_kwargs": {"enable_thinking": False},     # 사고 모드 끔 → 답만 받음
    }
    response = requests.post(base_url + "/v1/chat/completions", json=payload, timeout=600)
    response.raise_for_status()         # 서버가 오류 응답을 주면 여기서 멈춤
    data = response.json()              # 응답 글(JSON)을 dict로
    choices = data["choices"]           # 답 후보 리스트
    first = choices[0]                  # 첫 번째 답
    message = first["message"]
    answer = message["content"]         # 답 글
    if answer is None:                  # 내용이 없으면(None) 빈 답
        answer = ""
    return answer


def measure_server(path, variant):
    """④ VRAM + 한국어 5문항: llama-server를 켜서 VRAM 전후 차를 재고 5문항을 물은 뒤 끔.

    입력
      path: GGUF 파일 경로
      variant: 변형 이름(로그 파일 이름에 씀)
    반환: 두 값을 담은 dict
      vram_mib = 서버를 띄우며 늘어난 VRAM(MiB)
      ko5 = 5문항 정오(예 "OOOXO")
    """
    log_name = f"ex05_server_{variant}.log"
    server = ax.start_llama_server(path, port=PORT, ctx=8192, log_name=log_name)    # 서버 켜기
    vram_mib = server["vram_after_load"] - server["vram_before"]
    marks = ""
    for item in GOLDEN:
        answer = ask(server["base_url"], item["question"])
        hit = False
        for keyword in item["keywords"]:    # 정답 키워드 중 하나라도 답에 있으면 정답
            if keyword in answer:
                hit = True
                break
        if hit:
            marks = marks + "O"
        else:
            marks = marks + "X"
    ax.stop_llama_server(server)            # 서버 끄기 (다음 변형을 위해 VRAM을 비움)
    return {"vram_mib": vram_mib, "ko5": marks}


def add_scores(rows):
    """표에 ko5_score(정답 수), flips_vs_q8(Q8_0 대비 정오가 바뀐 문항 수) 열을 더함.

    입력: rows: 표(행 dict의 리스트, 행마다 ko5 키가 있어야 함)
    반환: 없음 (rows의 행마다 두 키를 추가)
    """
    ref = ""
    for row in rows:                # 기준 = Q8_0 행의 5문항 정오
        if row["type"] == "Q8_0":
            ref = row["ko5"]
            break
    for row in rows:
        correct = 0
        for mark in row["ko5"]:     # O의 개수 = 정답 수
            if mark == "O":
                correct = correct + 1
        row["ko5_score"] = f"{correct}/5"
        row["flips_vs_q8"] = count_flips(row["ko5"], ref)


def measure(chunks):
    """실습 2: 변형마다 크기, KLD, 속도, VRAM, 한국어 5문항을 재서 표로 만듦.

    입력: chunks: KLD 측정에 쓸 청크 수(--chunks)
    반환: 표(행 dict의 리스트, 변형마다 한 행, 키는 COLUMNS)
    """
    f16 = gguf("f16")
    n_params = os.path.getsize(f16) * 8 / 16    # 파라미터 수: F16은 파라미터 하나가 16bit
    base = os.path.join(ax.WORK, "base.kld")    # 기준 logits 파일
    if not os.path.exists(base):                # ① 기준 logits 저장 (한 번 만들면 다시 씀)
        # 원본 F16이 평가 텍스트의 토큰마다 낸 확률 분포(P)를 파일로 저장해 둠
        # → 나중에 양자화 모델(Q)과 비교할 "정답지" 역할
        # 터미널: llama-perplexity -m <F16> -f <평가 텍스트> -c 512 --chunks <청크 수> -ngl 99
        #                          --kl-divergence-base <기준 파일>
        #   -c 512: 한 번에 읽는 길이(청크, 토큰)
        #   --chunks: 청크 몇 개를 볼지 (20이면 빠른 확인, 기본 100)
        wiki_path = os.path.join(ax.DATA, "wiki_test.txt")     # 평가 텍스트
        command = [ax.tool("llama-perplexity"), "-m", f16, "-f", wiki_path,
                   "-c", "512", "--chunks", str(chunks), "-ngl", "99",
                   "--kl-divergence-base", base]
        ax.run(command, log_file=os.path.join(ax.LOGS, "ex05_base.log"))
    rows = []
    for variant in VARIANTS:
        if variant == "F16":        # 원본은 build의 f16 파일
            path = f16
        else:
            path = gguf(variant)
        size = os.path.getsize(path)            # 파일 크기(바이트)
        row = {}
        row["type"] = variant
        row["gb"] = round(size / 10 ** 9, 3)            # GB = 바이트 ÷ 10^9
        row["bpw"] = round(size * 8 / n_params, 2)      # bpw = 파일 비트 수 ÷ 파라미터 수
        if variant == "F16":        # 기준 자신: KLD 0, 1등 일치율 100%
            row["kld_mean"] = 0.0
            row["kld_99"] = 0.0
            row["same_top_p"] = 100.0
            row["kld_999"] = 0.0
        else:                       # ② KLD
            # 변형 모델(Q)을 같은 기준 파일(P)과 비교해 KLD를 잼
            # 평가할 토큰은 기준 파일 안에 이미 들어 있으므로 -f(평가 텍스트)가 필요 없음
            # 터미널: llama-perplexity -m <변형 파일> --kl-divergence-base <기준 파일> --kl-divergence -ngl 99
            command = [ax.tool("llama-perplexity"), "-m", path,
                       "--kl-divergence-base", base, "--kl-divergence", "-ngl", "99"]
            log_file = os.path.join(ax.LOGS, f"ex05_kld_{variant}.log")
            output = ax.run(command, log_file=log_file)    # llama-perplexity가 화면에 낸 글 전체
            # 출력 글에서 숫자 네 개(kld_mean, kld_99, same_top_p, kld_999)를 꺼내 표의 행에 옮김
            kld_values = parse_kld(output)
            for key in kld_values:
                row[key] = kld_values[key]
        speed = measure_speed(path)             # ③ 속도
        row["pp512"] = speed["pp512"]
        row["tg128"] = speed["tg128"]
        served = measure_server(path, variant)  # ④ VRAM + 한국어 5문항
        row["vram_mib"] = served["vram_mib"]
        row["ko5"] = served["ko5"]
        rows.append(row)
        print(row, flush=True)                  # 변형 하나를 잴 때마다 바로 화면에 표시
    add_scores(rows)  # ko5_score, flips_vs_q8 열 추가
    return rows


# ---------- 표와 그림 ----------
def find_knee(rows, jump=0.05):
    """무릎점 = 큰 쪽부터 한 단계씩 내릴 때 평균 KLD가 jump 이상 늘어나는 첫 단계의 '바로 위' 변형.

    입력
      rows: 표(행 dict의 리스트, 키 type, gb, kld_mean)
      jump: 급증 기준(4bit 실용 상한 0.05)
    반환: 무릎점 변형 이름(문자열), KLD가 있는 변형이 없으면 "-"
    - 8B 예: Q4_K_M → Q3_K_M +0.07 → 무릎점 Q4_K_M
    - GiB는 Q6_K 아래로 단계당 약 0.8로 거의 일정하게 줄어서(Q8_0 → Q6_K만 −1.8) 판정에 쓰지 않음
    - GB와 KLD는 단위가 달라 직접 비교 불가
    """
    # 행 하나 예) {"type": "Q4_K_M", "gb": 4.58, "kld_mean": 0.031}

    # ① 고르기: KLD가 0보다 큰 행만 (KLD가 0인 F16 원본은 비교 대상이 아니므로 빠짐)
    kept = []
    for row in rows:
        if row["kld_mean"] > 0:
            kept.append(row)

    # ② 정렬: 파일이 큰 것(gb가 큰 것)부터 작은 것 순서로
    #    거품 정렬 — 이웃한 두 행을 비교해 순서가 틀렸으면 자리를 바꾸고, 이걸 행 수만큼 되풀이
    for turn in range(len(kept)):
        for i in range(len(kept) - 1):
            upper = kept[i]
            lower = kept[i + 1]
            if upper["gb"] < lower["gb"]:   # 앞이 더 작으면 순서가 틀림 → 자리 바꿈
                kept[i] = lower
                kept[i + 1] = upper

    # ③ 비교: 큰 쪽부터 한 단계씩 내려가며 KLD가 얼마나 늘었는지 봄
    #    늘어난 양(gap)이 jump(0.05) 이상이면 "여기서 품질이 확 떨어짐"
    #    → 떨어지기 직전 변형(upper)이 무릎점
    #    예) Q4_K_M 0.031 → Q3_K_M 0.10: +0.069 ≥ 0.05 → 무릎점 Q4_K_M
    for i in range(len(kept) - 1):
        upper = kept[i]
        lower = kept[i + 1]
        gap = lower["kld_mean"] - upper["kld_mean"]
        if gap >= jump:
            return upper["type"]

    # ④ 급증이 한 번도 없었을 때
    if len(kept) == 0:
        return "-"                          # 비교할 변형 자체가 없음
    return kept[len(kept) - 1]["type"]      # 끝까지 괜찮음 → 가장 작은 변형이 무릎점


def plot(rows, out_path, title="Qwen3.5-0.8B GGUF variants"):
    """KLD vs 크기 그림을 png로 저장 (무릎점은 빨간 원).

    입력
      rows: 표(행 dict의 리스트, 키 type, gb, kld_mean)
      out_path: 저장할 png 경로
      title: 그림 제목
    반환: 없음
    """
    names = []      # 점 옆에 쓸 변형 이름
    sizes = []      # 가로축: 파일 크기(GB)
    klds = []       # 세로축: 평균 KLD
    for row in rows:
        if row["kld_mean"] > 0:     # KLD 0인 F16과 값이 없는 행은 그리지 않음
            names.append(row["type"])
            sizes.append(row["gb"])
            klds.append(row["kld_mean"])
    knee = find_knee(rows)
    figure = plt.figure(figsize=[7, 4.5])               # 그림 크기: 가로 7, 세로 4.5인치
    axes = figure.add_subplot(1, 1, 1)                  # 그래프 칸 하나
    axes.plot(sizes, klds, "o-", color="#1f4e79")       # 점(o)을 선(-)으로 이음
    for i in range(len(names)):                         # 점마다 오른쪽 위에 변형 이름
        axes.annotate(names[i], [sizes[i], klds[i]], textcoords="offset points",
                      xytext=[5, 5], fontsize=9)
    knee_sizes = []
    knee_klds = []
    for i in range(len(names)):                         # 무릎점 변형의 좌표
        if names[i] == knee:
            knee_sizes.append(sizes[i])
            knee_klds.append(klds[i])
    axes.scatter(knee_sizes, knee_klds, s=220, facecolors="none", edgecolors="red",
                 linewidths=2, label=f"knee: {knee}")   # 무릎점에 빨간 원
    axes.set_yscale("log")                              # 세로축은 로그 눈금
    axes.set_xlabel("file size (GB)")
    axes.set_ylabel("mean KLD vs base (log)")
    axes.axhline(0.1, ls="--", c="gray", lw=0.8)        # 경험칙 ~0.1 체감 차이 선
    if len(sizes) > 0:
        axes.text(max(sizes), 0.1, " ~0.1 noticeable", va="bottom", ha="right", fontsize=8)
    axes.set_title(title)
    axes.legend()
    figure.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    figure.savefig(out_path, dpi=130)
    plt.close(figure)


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅, 로그, 시각화
#   debug_: 검증
#   log_: 화면 출력
#   viz_: 그래프
def main():
    """실행 순서: 인자 → 폴더 → build → measure → 표 → 그림 → 보고 → 검증 (입력: 없음 / 반환: 없음)."""
    args = setup_args()
    setup_dirs()
    if args.self_test:      # GPU 없이 손계산과 먼저 대조
        debug_self_test()
        return
    run_build(args)
    if args.stage == "build":   # 생성만 할 때는 측정 표가 아직 없음 → 여기서 끝
        log_build_only()
        return
    run_measure(args)
    rows = setup_table()
    viz_kld_vs_size(rows)
    knee = run_find_knee(rows)
    log_report(rows, knee)
    debug_check_results(rows)


def setup_args():
    """실행 인자 읽기 (입력: 없음 / 반환: args → args.stage, args.chunks, args.self_test)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "build", "measure", "plot"], default="all")
    parser.add_argument("--chunks", type=int, default=100)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    return args


def setup_dirs():
    """results, logs, work 폴더 준비 (입력: 없음 / 반환: 없음)."""
    ax.ensure_dirs()


def debug_self_test():
    """KLD, flips, 무릎점을 손계산과 대조 + 그림 경로 확인 (입력: 없음 / 반환: 없음)."""
    self_test()


def run_build(args):
    """실습 1: F16 변환 → 양자화 4종, imatrix 수집, IQ3_XXS 생성 (--stage all, build).

    입력: args: 실행 인자(args.stage) / 반환: 없음
    """
    if args.stage == "all" or args.stage == "build":    # measure, plot만 할 때는 건너뜀
        build()


def log_build_only():
    """--stage build만 했을 때: 만든 파일 위치, 다음 단계 안내 (입력: 없음 / 반환: 없음)."""
    print(f"[OK] build 완료 → {ax.WORK} GGUF 6종, 다음: --stage measure")


def run_measure(args):
    """실습 2: 변형별 KLD, 속도, VRAM, 한국어 5문항 측정 → 표 저장 (--stage all, measure).

    입력: args: 실행 인자(args.stage, args.chunks) / 반환: 없음
    """
    if args.stage == "all" or args.stage == "measure":  # build, plot만 할 때는 건너뜀
        rows = measure(args.chunks)
        save_table(rows)


def save_table(rows):
    """측정 표를 csv로 저장 (입력: rows: 표(행 dict의 리스트) / 반환: 없음)."""
    ax.save_csv(rows, COLUMNS, os.path.join(ax.RESULTS, "ex05_quant_table.csv"))


def setup_table():
    """저장된 측정 표 읽기, --stage plot은 이 표만으로 그림 (입력: 없음 / 반환: 표)."""
    rows = ax.load_csv(os.path.join(ax.RESULTS, "ex05_quant_table.csv"))
    return rows


def viz_kld_vs_size(rows):
    """KLD vs 크기 산점도 + 무릎점 표시 → png 저장 (입력: rows: 표 / 반환: 없음)."""
    plot(rows, os.path.join(ax.RESULTS, "ex05_kld_vs_size.png"))


def run_find_knee(rows):
    """무릎점 변형 찾기 (입력: rows: 표 / 반환: 무릎점 변형 이름)."""
    knee = find_knee(rows)
    return knee


def log_report(rows, knee):
    """측정 표, 해석 초안, 경험칙, 주의 출력 (입력: rows: 표, knee: 무릎점 이름 / 반환: 없음)."""
    print(ax.table_text(rows, COLUMNS))
    print()
    line = f"해석 한 줄(초안): 이 모델(0.8B)의 무릎점은 {knee} 근처"
    line = line + " — 절댓값 대신 순위, 모양을 8B 표와 비교할 것"
    print(line)
    line = "경험칙(표준 아님): ~0.01 무손실급, 0.01~0.05 4bit 실용, ~0.1 체감 차이, 0.3+ 비상용"
    line = line + ", 99% 꼬리가 평균의 10배면 경고"
    print(line)
    print("주의: 한국어 5문항은 체감 채점용(판정용 아님), KLD는 영어 Wikitext 기준")


def debug_check_results(rows):
    """구조, 물리 불변식 assert + [PASS] 출력 (KLD가 순서대로 커지는지는 단정하지 않음).

    입력: rows: 표 / 반환: 없음 (어긋나면 assert에서 멈춤)
    """
    assert len(rows) >= 4, "표에 변형이 4개 이상 있어야 함"
    sizes = {}
    for row in rows:
        value = row["kld_mean"]
        if not ax.is_missing(value):    # 값이 없는 칸(NaN)은 건너뜀
            assert value >= 0, "평균 KLD는 0 이상이어야 함"
        sizes[row["type"]] = row["gb"]  # 변형 이름 → 파일 크기
    assert sizes["F16"] > sizes["Q8_0"], "디스크 크기는 F16 > Q8_0 > Q3_K_M"
    assert sizes["Q8_0"] > sizes["Q3_K_M"], "디스크 크기는 F16 > Q8_0 > Q3_K_M"
    print("[PASS] ex05 통과 → results/ex05_quant_table.csv, results/ex05_kld_vs_size.png")


# 이 파일을 직접 실행했을 때만 main()을 부름 (다른 파일에서 import하면 실행하지 않음)
if __name__ == "__main__":
    main()
