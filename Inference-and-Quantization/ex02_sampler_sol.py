"""ex02 샘플러 직접 구현, 파라미터별 출력 비교 (M3 실습2, 정답)

- 대응 슬라이드: M3 실습 2 · 'greedy vs 샘플링' · 'temperature ⑤ · 해석' · '절단 ⑤ · 세 필터 비교표'
                · '샘플러 적용 순서 · llama-server 기본' · 'logprobs · 출력 예' · '재현성을 깨는 세 가지 원인'

학습 목표
- 모델 출력은 '다음 토큰 확률분포'일 뿐이고, 디코딩 전략이 그 분포에서 토큰을 고름
- temperature · top-k · top-p · min-p를 torch로 직접 구현
- 같은 분포에서 필터별 '살아남는 후보 수'와 엔트로피를 비교
- 설정별 8회 샘플 → 서로 다른 출력 개수(다양성)·distinct-2 비교
- seed 고정 시 재현, seed 변경 시 달라짐을 확인 (재현성)
- logprobs: 생성 토큰마다 top-5 후보와 로그확률 출력

TODO (q에서 비우는 곳 4개 · 모델 로드 · 생성 루프 · 통계 · 그림 · 검증은 제공)
- TODO(1) top_k_filter: 상위 k개 밖 -inf
- TODO(2) top_p_filter: 누적 확률이 처음 p 이상이 되는 칸까지
- TODO(3) min_p_filter: 1위 확률 × min_p 미만 -inf
- TODO(4) sample_next: greedy 분기 → 필터 체인 → temperature → 추첨

기호: logits (V,) = 다음 토큰 후보 V개의 점수 · V: 어휘 크기(Qwen3.5 약 24.8만) · k: top-k 개수 · p: top-p 누적 확률 기준 · min_p: 1위 확률 대비 비율 · -inf: softmax 뒤 확률 0이 되는 값
모델: Qwen/Qwen3.5-0.8B (transformers, bf16, CUDA) — 전체 로짓(248k vocab)을 직접 다루기 위해 HF 사용
입력: 채팅 템플릿 적용(encode · enable_thinking=False) — model(ids) 직접 호출은 서버와 달리 템플릿을 자동으로 넣지 않음
실행: pyc ex02_sampler_sol.py
산출: results/ex02_sampler.json, results/ex02_filter_candidates.png
"""

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import axlab_common as ax

PROMPT = "한국의 가을 풍경을 묘사하는 한 문장:"
N_SAMPLES = 8
MAX_NEW = 48  # 답 한 문장이 끝까지 나오는 길이 (답이 끝나면 <|im_end|>에서 먼저 멈춤)
SETTINGS = {
    "greedy": dict(temperature=0.0),
    "t0.7": dict(temperature=0.7),
    "t1.0": dict(temperature=1.0),
    "t1.5": dict(temperature=1.5),
    "t1.0_topk20": dict(temperature=1.0, top_k=20),
    "t1.0_topp0.9": dict(temperature=1.0, top_p=0.9),
    "t1.0_minp0.1": dict(temperature=1.0, min_p=0.1),
    "t1.5_minp0.1": dict(temperature=1.5, min_p=0.1),
}
TOP_P_EPS = 1e-6  # top-p 반올림 여유: 0.5 · 0.3처럼 누적이 p(0.8)와 같아야 할 때 float32로 0.79999995가 돼도 그 칸에서 멈춤


# ---------- 샘플러 부품 ----------
def apply_temperature(logits: torch.Tensor, t: float) -> torch.Tensor:
    return logits / t


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """상위 k개 밖은 -inf. 점수가 같은 칸이 여럿이어도 정확히 k칸만 남김(llama.cpp와 같음 · k가 V보다 크면 V칸)."""
    # TODO-BEGIN(1): 상위 k개만 남기고 나머지 칸은 -inf
    k = min(k, logits.shape[-1])  # 어휘보다 큰 k는 어휘 크기로 줄임
    idx = torch.topk(logits, k).indices  # 점수 순위로 고른 자리 k개 (동점이어도 k개)
    out = torch.full_like(logits, float("-inf"))
    return out.scatter(-1, idx, logits.gather(-1, idx))
    # TODO-END


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """확률 내림차순 누적합이 처음으로 p 이상이 되는 칸까지만 남김(최소 1개).
    슬라이드 '절단 ② · top-p = 0.9 누적 확률 기준'과 같은 정의 · llama.cpp도 누적 ≥ p에서 멈춤.
    누적과 p를 견줄 때 반올림 여유 TOP_P_EPS를 둠 → 10진 소수 확률 예도 정의대로 나옴."""
    # TODO-BEGIN(2): 확률 내림차순 누적합이 처음 p 이상이 되는 칸까지만 남김(최소 1개)
    sorted_logits, idx = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    # 자기 자신 이전 누적이 이미 p 이상이면 제거 · TOP_P_EPS는 반올림 여유 (예: 0.70 + 0.10 = 0.80, p = 0.8 → 2개)
    remove = cum - probs >= p - TOP_P_EPS
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    return out.scatter(-1, idx, sorted_logits)
    # TODO-END


def min_p_filter(logits: torch.Tensor, min_p: float) -> torch.Tensor:
    """최대 확률 × min_p 미만인 토큰 제거 — 분포가 뾰족하면 적게, 평평하면 많이 남김."""
    # TODO-BEGIN(3): 확률이 (1위 확률 × min_p) 미만인 칸은 -inf
    probs = torch.softmax(logits, dim=-1)
    thr = probs.max(dim=-1, keepdim=True).values * min_p
    return logits.masked_fill(probs < thr, float("-inf"))
    # TODO-END


def sample_next(logits: torch.Tensor, gen: torch.Generator, temperature: float = 1.0,
                top_k: int | None = None, top_p: float | None = None,
                min_p: float | None = None) -> int:
    """llama.cpp 기본 순서와 같은 계열: top-k → top-p → min-p → temperature → 샘플."""
    # TODO-BEGIN(4): greedy 분기 → top-k → top-p → min-p → temperature → softmax → 추첨
    if temperature == 0.0:
        return int(torch.argmax(logits))
    x = logits.float()
    if top_k:
        x = top_k_filter(x, top_k)
    if top_p:
        x = top_p_filter(x, top_p)
    if min_p:
        x = min_p_filter(x, min_p)
    x = apply_temperature(x, temperature)
    probs = torch.softmax(x, dim=-1)
    return int(torch.multinomial(probs, 1, generator=gen))
    # TODO-END


# ---------- 생성 루프 (KV 캐시 사용) ----------
def encode(tok, prompt: str) -> torch.Tensor:
    """채팅 템플릿 적용 → 토큰 id (1, n). 서버(/v1/chat/completions)가 자동으로 하던 일을 직접 함.
    결과 문자열은 ex01 /apply-template과 같은 형식:
    <|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    # 문자열 속 <|im_start|> 등은 특수 토큰 하나로 바뀜 · 템플릿이 이미 감쌌으므로 특수 토큰 추가는 끔
    return tok(text, return_tensors="pt", add_special_tokens=False).input_ids


@torch.no_grad()
def generate(model, tok, prompt: str, seed: int, want_logprobs: bool = False, **cfg) -> dict:
    gen = torch.Generator(device=model.device).manual_seed(seed)
    stop_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}  # 채팅 모델은 답 끝에 <|im_end|>를 냄
    ids = encode(tok, prompt).to(model.device)
    out = model(ids, use_cache=True)
    past = out.past_key_values
    logits = out.logits[0, -1]
    toks, lps = [], []
    for _ in range(MAX_NEW):
        nxt = sample_next(logits, gen, **cfg)
        if want_logprobs:
            lp = torch.log_softmax(logits.float(), -1)
            top = torch.topk(lp, 5)
            top5 = []
            for rank in range(len(top.indices)):  # 1위부터 차례로 (토큰 문자열, 로그확률) ('logprobs · 출력 예')
                top5.append((tok.decode([int(top.indices[rank])]), round(float(top.values[rank]), 3)))
            lps.append({"chosen": tok.decode([nxt]), "chosen_lp": round(float(lp[nxt]), 3),
                        "top5": top5})
        toks.append(nxt)
        if nxt in stop_ids:
            break
        out = model(torch.tensor([[nxt]], device=model.device), past_key_values=past,
                    use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1]
    return {"text": tok.decode(toks, skip_special_tokens=True), "logprobs": lps}


def entropy_bits(logits: torch.Tensor) -> float:
    # 단위 bit(log2) · 상한 log2(V) ≈ 17.9 (V: 어휘 약 24.8만 칸이 모두 같은 확률일 때)
    # 슬라이드 'temperature ⑤ · 해석' 그래프는 후보 4개 엔트로피를 상한(ln 4)으로 나눠 0~1로 맞춘 값 → 방향(T ↑ → 엔트로피 ↑)만 비교
    p = torch.softmax(logits.float(), -1)
    p = p[p > 0]
    return float(-(p * torch.log2(p)).sum())


def candidate_stats(model, tok) -> dict:
    """프롬프트(채팅 템플릿 적용) 직후 한 위치의 분포에 각 필터를 적용했을 때 살아남는 후보 수."""
    ids = encode(tok, PROMPT).to(model.device)  # generate와 같은 입력 → logprobs 첫 토큰과 같은 분포
    logits = model(ids).logits[0, -1].float()
    stats = {"entropy_bits_t1": round(entropy_bits(logits), 3),
             "entropy_bits_t0.7": round(entropy_bits(logits / 0.7), 3),
             "entropy_bits_t1.5": round(entropy_bits(logits / 1.5), 3)}
    # 필터마다 -inf가 아닌 칸 수 = 살아남는 후보 수
    stats["top_k=20"] = int(torch.isfinite(top_k_filter(logits, 20)).sum())
    stats["top_p=0.9"] = int(torch.isfinite(top_p_filter(logits, 0.9)).sum())
    stats["top_p=0.9@t1.5"] = int(torch.isfinite(top_p_filter(logits / 1.5, 0.9)).sum())
    stats["min_p=0.1"] = int(torch.isfinite(min_p_filter(logits, 0.1)).sum())
    stats["min_p=0.05"] = int(torch.isfinite(min_p_filter(logits, 0.05)).sum())
    return stats


def distinct_2(texts: list[str]) -> float:
    grams, total = set(), 0
    for t in texts:
        chars = list(t)
        for i in range(len(chars) - 1):  # 이웃한 두 글자 chars[i] · chars[i + 1] = 2-gram 하나
            grams.add(chars[i] + chars[i + 1])
            total += 1
    if not total:  # 2-gram이 하나도 없으면 0
        return 0.0
    return round(len(grams) / total, 3)  # 서로 다른 2-gram 수 ÷ 전체 2-gram 수


# ---------- wrapper 이름표 ----------
# 실제 동작: setup_ 준비 · run_ 실행 · save_ 저장
# 디버깅·로그·시각화: debug_ 검증 · log_ 화면 출력 · viz_ 그래프
def main() -> None:
    setup_dirs()
    tok, model = setup_model()
    res = run_candidate_stats(model, tok) #TODO(1,2,3)
    run_generate_all_settings(model, tok, res) #TODO(1,2,3,4)
    run_reproducibility(model, tok, res) #TODO(1,2,3,4)
    run_logprobs(model, tok, res) #TODO(1,2,3,4)
    save_results(res)
    c = run_pick_candidates(res)
    viz_filter_candidates(c)
    log_report(c, res)
    debug_check_results(res)


def setup_dirs() -> None:
    """results · logs · work 폴더 준비"""
    ax.ensure_dirs()


def setup_model() -> tuple:
    """토크나이저 · 모델 로드"""
    tok = AutoTokenizer.from_pretrained(ax.HF_BASE)
    model = AutoModelForCausalLM.from_pretrained(ax.HF_BASE, dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    return tok, model


def run_candidate_stats(model, tok) -> dict:
    """결과 dict 시작 · 필터별 생존 후보 수 · 엔트로피 계산"""
    res = {"prompt": PROMPT, "candidates": candidate_stats(model, tok), "settings": {}} #TODO(1,2,3)
    return res


def run_generate_all_settings(model, tok, res) -> None:
    """설정마다 N_SAMPLES회 생성 → 서로 다른 출력 수 · distinct-2 기록"""
    for name, cfg in SETTINGS.items():
        outs = []
        for s in range(N_SAMPLES):  # seed 0, 1, …를 바꿔 가며 N_SAMPLES회 생성
            outs.append(generate(model, tok, PROMPT, seed=s, **cfg)["text"]) #TODO(1,2,3,4)
        res["settings"][name] = {"unique": len(set(outs)), "distinct2": distinct_2(outs),
                                 "examples": outs[:3]}
        log_setting_result(name, outs)


def log_setting_result(name, outs) -> None:
    """설정 하나의 다양성 · 첫 출력 앞부분 출력"""
    print(f"{name:14s} unique={len(set(outs))}/{N_SAMPLES} d2={distinct_2(outs)} | {outs[0][:40]!r}")


def run_reproducibility(model, tok, res) -> None:
    """같은 seed 2회 · 다른 seed 1회 생성 → 출력 일치 여부 기록"""
    # 재현성
    a = generate(model, tok, PROMPT, seed=42, temperature=1.0)["text"] #TODO(1,2,3,4)
    b = generate(model, tok, PROMPT, seed=42, temperature=1.0)["text"] #TODO(1,2,3,4)
    c = generate(model, tok, PROMPT, seed=7, temperature=1.0)["text"] #TODO(1,2,3,4)
    res["reproducibility"] = {"same_seed_equal": a == b, "diff_seed_equal": a == c}


def run_logprobs(model, tok, res) -> None:
    """greedy 생성의 앞 6토큰 top-5 후보 · 로그확률 기록"""
    # logprobs
    res["logprobs_greedy"] = generate(model, tok, PROMPT, seed=0, want_logprobs=True, #TODO(1,2,3,4)
                                      temperature=0.0)["logprobs"][:6]


def save_results(res) -> None:
    """결과 json 저장"""
    (ax.RESULTS / "ex02_sampler.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                                 encoding="utf-8")


def run_pick_candidates(res) -> dict:
    """결과에서 필터별 후보 수 꺼내기"""
    c = res["candidates"]
    return c


def viz_filter_candidates(c) -> None:
    """필터별 생존 후보 수 막대 그래프(로그 축) → PNG 저장"""
    keys = []
    counts = []
    for k in c:  # 엔트로피 3개는 빼고 필터별 생존 수만 막대로
        if not k.startswith("entropy"):
            keys.append(k)
            counts.append(c[k])
    plt.figure(figsize=(6, 3.5))
    plt.bar(keys, counts, color="#446AF3")
    plt.yscale("log")
    plt.ylabel("surviving candidates (log)")
    plt.title("Filters on one next-token distribution (Qwen3.5-0.8B)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(ax.RESULTS / "ex02_filter_candidates.png", dpi=150)


def log_report(c, res) -> None:
    """후보 수 · 재현성 · logprobs 앞 3토큰 출력"""
    print(json.dumps({"candidates": c, "repro": res["reproducibility"]}, ensure_ascii=False))
    for row in res["logprobs_greedy"][:3]:
        print(row)


def debug_check_results(res) -> None:
    """greedy 1개 · 재현성 · temperature별 다양성 assert + [PASS] 출력"""
    assert res["settings"]["greedy"]["unique"] == 1, "greedy는 seed와 무관하게 1개여야 함"
    assert res["reproducibility"]["same_seed_equal"] and not res["reproducibility"]["diff_seed_equal"]
    assert res["settings"]["t1.5"]["unique"] >= res["settings"]["t0.7"]["unique"]
    print("[PASS] ex02 통과")


if __name__ == "__main__":
    main()
