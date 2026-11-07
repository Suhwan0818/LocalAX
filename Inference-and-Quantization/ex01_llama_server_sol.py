"""ex01 llama-server로 GGUF 모델 구동 (M3 실습1, 정답)

- 대응 슬라이드: M3 실습 1 · 'llama-server 기동 옵션 5개' · 'llama-server 엔드포인트 5개' · 'messages 배열의 문자열 직렬화'
                · 'llama-server 기동 로그 읽기' · '추론 지표 · TTFT와 TPS'

학습 목표
- GGUF 1파일 = 가중치 + 토크나이저 + 챗 템플릿 + 메타데이터임을 /props로 확인
- 챗 템플릿이 messages를 어떤 문자열로 바꾸는지 /apply-template로 확인 (thinking on/off 비교)
- OpenAI 호환 API(/v1/chat/completions)로 호출, 스트리밍으로 TTFT·TPS 직접 측정
- 서버 자체 timings(prompt_per_second, predicted_per_second)와 직접 측정치 비교
- E2E(요청 → 마지막 토큰)도 클라이언트 · 서버 양쪽에서 기록 (stream.e2e_s · server_timings.e2e_s)
  · 슬라이드 E2E 0.76 s = 첫 호출(스트리밍)의 로그 'total time' 줄
  · server_timings는 두 번째 호출 → 접두부 KV 재사용(cached_tokens 37)으로 프리필이 짧아 더 작게 나옴

TODO (q에서 비우는 곳 4개 · 서버 기동 · /props · 출력 · 검증은 제공)
- TODO(1) apply_template: /apply-template 호출 → 모델이 보는 프롬프트 문자열
- TODO(2) stream_measure: 스트리밍 조각마다 첫 조각 시각 · 조각 수 · 글자 기록
- TODO(3) stream_measure: TTFT · 디코드 TPS · E2E 계산
- TODO(4) server_timings: 응답 timings 필드 → 프리필 · 디코드 속도 · 서버 E2E

실행: pyc ex01_llama_server_sol.py
산출: results/ex01_server.json
"""

import json
import time

import requests
from openai import OpenAI

import axlab_common as ax

MODEL_KEY = "qwen35_4b_q4km"
PORT = 8091
MESSAGES = [
    {"role": "system", "content": "너는 간결하게 답하는 한국어 조수다."},
    {"role": "user", "content": "KV 캐시가 무엇인지 두 문장으로 설명해줘."},
]


def show_props(base: str) -> dict:
    """/props: 서버가 GGUF에서 읽어 온 메타데이터(챗 템플릿, 컨텍스트 길이 등)."""
    p = requests.get(f"{base}/props", timeout=10).json()
    tmpl = p.get("chat_template", "")
    return {"n_ctx": p.get("default_generation_settings", {}).get("n_ctx"),
            "model_path": p.get("model_path"), "chat_template_chars": len(tmpl),
            "chat_template_head": tmpl[:200]}


def apply_template(base: str, thinking: bool) -> str:
    """/apply-template: messages → 모델이 실제로 보는 프롬프트 문자열."""
    # TODO-BEGIN(1): /apply-template에 messages · enable_thinking을 POST → 응답의 prompt 문자열 반환
    r = requests.post(f"{base}/apply-template", json={
        "messages": MESSAGES, "chat_template_kwargs": {"enable_thinking": thinking}}, timeout=10)
    r.raise_for_status()
    return r.json()["prompt"]
    # TODO-END


def stream_measure(client: OpenAI, max_tokens: int = 128) -> dict:
    """스트리밍 응답으로 TTFT(첫 토큰까지)와 디코드 TPS를 클라이언트 쪽에서 측정."""
    t0 = time.perf_counter()
    first = None
    n_chunks = 0
    text = []
    # TODO-BEGIN(2): 스트리밍 요청 → 글자가 든 조각마다 첫 조각 시각(first) · 조각 수(n_chunks) · 글자(text) 기록
    stream = client.chat.completions.create(
        model="local", messages=MESSAGES, max_tokens=max_tokens, temperature=0.0, stream=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    for ch in stream:
        delta = None  # choices가 빈 조각(사용량 등)은 글자 없음
        if ch.choices:
            delta = ch.choices[0].delta.content
        if delta:
            if first is None:
                first = time.perf_counter()
            n_chunks += 1
            text.append(delta)
    # TODO-END
    t1 = time.perf_counter()
    # TODO-BEGIN(3): TTFT · 디코드 TPS · E2E 계산 ('추론 지표 · TTFT와 TPS')
    ttft = first - t0  # TTFT = 첫 토큰 시각 − 요청 시각
    tps = 0.0  # 조각이 1개 이하면 디코드 구간 없음
    if n_chunks > 1:  # TPS = 첫 조각 뒤 조각 수(≈ 토큰 수) ÷ 걸린 시간 ('추론 지표 · TTFT와 TPS')
        tps = (n_chunks - 1) / (t1 - first)
    e2e = t1 - t0  # E2E = 마지막 조각 시각 − 요청 시각 (≈ TTFT + 토큰 수 ÷ TPS)
    # TODO-END
    return {"ttft_s": round(ttft, 4), "decode_tps_client": round(tps, 1), "chunks": n_chunks,
            "text": "".join(text), "e2e_s": round(e2e, 4)}


def server_timings(base: str, max_tokens: int = 128) -> dict:
    """비스트리밍 1회 호출 → 응답의 timings 필드(llama-server 확장)를 읽음.
    stream_measure 다음 호출이라 같은 프롬프트 접두부를 KV 캐시에서 재사용함 (usage의 cached_tokens)."""
    r = requests.post(f"{base}/v1/chat/completions", json={
        "messages": MESSAGES, "max_tokens": max_tokens, "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False}}, timeout=120).json()
    # TODO-BEGIN(4): 응답의 timings(llama-server 확장 필드) → 프리필 · 디코드 토큰 수와 속도 · 서버 E2E를 dict로 반환
    t = r.get("timings", {})
    e2e_ms = t.get("prompt_ms", 0) + t.get("predicted_ms", 0)  # 서버 E2E = 프리필 ms + 디코드 ms (이 호출의 로그 total time 줄과 같음 · 캐시 재사용분만큼 프리필이 짧음)
    return {"prompt_n": t.get("prompt_n"), "prompt_tps": round(t.get("prompt_per_second", 0), 1),
            "predicted_n": t.get("predicted_n"),
            "decode_tps": round(t.get("predicted_per_second", 0), 1),
            "usage": r.get("usage"), "e2e_s": round(e2e_ms / 1000, 3)}
    # TODO-END


# ---------- wrapper 이름표 ----------
# 실제 동작: setup_ 준비 · run_ 실행 · save_ 저장
# 디버깅·로그·시각화: debug_ 검증 · log_ 화면 출력 · viz_ 그래프
def main() -> None:
    setup_dirs()
    model = setup_model_path()
    props, p_off, p_on, client_m, server_m, vram = run_server_measure(model) #TODO(1,2,3,4)
    res = run_build_results(props, p_off, p_on, client_m, server_m, vram)
    save_results(res)
    log_report(res, p_off)
    debug_check_results(p_off, p_on, client_m, server_m)


def setup_dirs() -> None:
    """results · logs · work 폴더 준비"""
    ax.ensure_dirs()


def setup_model_path() -> str:
    """HF 캐시에서 GGUF 경로 찾기 · 없으면 다운로드"""
    model = ax.model_path(MODEL_KEY)
    return model


def run_server_measure(model) -> tuple:
    """llama-server 기동 → /props · 템플릿 · 스트리밍 · 서버 timings · VRAM 측정 → 서버 종료"""
    with ax.llama_server(model, port=PORT, ctx=8192, log_name="ex01_llama_server.log") as srv:
        base = srv["base_url"]
        client = OpenAI(base_url=f"{base}/v1", api_key="none")
        props = show_props(base)
        p_off = apply_template(base, thinking=False) #TODO(1)
        p_on = apply_template(base, thinking=True) #TODO(1)
        client_m = stream_measure(client) #TODO(2,3)
        server_m = server_timings(base) #TODO(4)
        vram = srv["vram_after_load"] - srv["vram_before"]
    return props, p_off, p_on, client_m, server_m, vram


def run_build_results(props, p_off, p_on, client_m, server_m, vram) -> dict:
    """모델 · props · VRAM · 템플릿 · 측정값을 결과 dict로 묶기"""
    res = {"model": MODEL_KEY, "props": props, "vram_delta_mib": vram,
           "template_thinking_off": p_off, "template_thinking_on": p_on,
           "stream": client_m, "server_timings": server_m}
    return res


def save_results(res) -> None:
    """결과 json 저장"""
    (ax.RESULTS / "ex01_server.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                                encoding="utf-8")


def log_report(res, p_off) -> None:
    """측정 요약(긴 템플릿 제외) · thinking off 템플릿 출력"""
    summary = {}
    for k, v in res.items():  # 긴 템플릿 문자열 두 개는 빼고 출력
        if not k.startswith("template"):
            summary[k] = v
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("--- 템플릿(thinking off) ---\n" + p_off)


def debug_check_results(p_off, p_on, client_m, server_m) -> None:
    """ChatML 토큰 · thinking on/off 차이 · 측정값 양수 확인 → [PASS] 출력"""
    assert "<|im_start|>" in p_off, "Qwen 계열 ChatML 토큰이 보여야 함"
    assert p_off != p_on, "thinking on/off에 따라 템플릿 결과가 달라야 함"
    assert client_m["ttft_s"] > 0 and server_m["decode_tps"] > 0
    print("[PASS] ex01 통과")


if __name__ == "__main__":
    main()
