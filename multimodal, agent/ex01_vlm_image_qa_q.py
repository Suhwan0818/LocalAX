"""ex01 로컬 VLM 이미지 질의와 해상도 스윕: 이미지 토큰 수, 지연, 판독 (M9 실습 1)

학습 목표
- llama-server에 VLM(모델 + 이미지 입력용 mmproj)을 올리고 이미지 질문(image_qa, 16문항)을 직접 보내 봄
- 이미지의 긴 변을 바꾸면 이미지 토큰 수, 프롬프트 길이, 지연, 판독 성공이 함께 움직임을 잼
- 예상 이미지 토큰(32px 네모 수)과 실제 이미지 몫(프롬프트 토큰 − 글 몫)을 나란히 기록
- 덱 '이미지 한 장의 토큰 수 계산', '요청 한 건의 토큰 구성'의 식을 실제 값과 맞춰 봄

TODO (q에서 비우는 함수 2개, 서버 켜기, 이미지 질문, 채점, 저장은 제공)
- TODO(1) expected_image_tokens: 가로와 세로를 32px 칸으로 나눠 예상 이미지 토큰 수 계산
- TODO(2) split_request_tokens: 요청 토큰을 글, 이미지, 출력 몫으로 나눔
- --self-test는 TODO(1), (2)만 씀 → GPU 없이 덱의 손계산과 먼저 대조

- 기호
  VLM: 이미지와 글을 함께 읽는 언어 모델 (Qwen3.5-4B, GGUF 4비트)
  mmproj: 이미지를 토큰으로 바꾸는 부분(비전 인코더 + 프로젝터)을 담은 파일
  px: 픽셀
  긴 변: 이미지의 가로와 세로 중 긴 쪽의 픽셀 수
  32px: 토큰 한 칸이 덮는 네모의 한 변 (16px 패치 2 × 2를 묶음)
  width, height: 이미지의 가로, 세로 (px)
  예상 이미지 토큰: (가로 ÷ 32) × (세로 ÷ 32)를 반올림한 값
  prompt_tokens: 서버가 센 프롬프트 토큰 수 (글 + 이미지)
  completion_tokens: 모델이 만든 출력 토큰 수
  글 몫(text_tokens): 이미지 없이 같은 질문만 보냈을 때의 prompt_tokens
  이미지 몫(image_tokens): prompt_tokens − 글 몫 (이미지 시작, 끝 표시 토큰 포함)
  요청 토큰: 글 몫 + 이미지 몫 + 출력 토큰
  hit: 정답 후보 문자열이 답 안에 있으면 맞음 (공백, 대소문자 무시)
  accuracy: 맞힌 문항 수 ÷ 문항 수
  latency_s: 요청 하나에 걸린 시간 (초)
실행: pyc ex01_vlm_image_qa_q.py   (llama-server를 켜서 GPU 사용)
      pyc ex01_vlm_image_qa_q.py --self-test   (GPU 없이 손계산 대조)
산출: results/ex01_image_qa.json
      (sweep 행 키: edge, prompt_tokens, latency_s, answer, hit, expected_image_tokens,
       image_tokens, output_tokens, request_tokens)
"""

import argparse

import axlab_common as ax
import mm_common as mm
import serving_utils

EDGES = [224, 448, 672, 896, 1344]   # 해상도 스윕에서 맞출 긴 변 (px)
TOKEN_PX = 32           # 토큰 한 칸 = 32px 네모 (덱 '이미지 한 장의 토큰 수 계산')
QA_EDGE = 896           # 이미지 질문은 긴 변 896으로 맞춰 보냄
QA_MAX_TOKENS = 24      # 이미지 질문의 답 최대 토큰 수
SWEEP_MAX_TOKENS = 16   # 해상도 스윕의 답 최대 토큰 수


def expected_image_tokens(width, height):
    """예상 이미지 토큰 수 = 가로 칸 수 × 세로 칸 수 (칸 = 32px 네모).

    입력
      width: 이미지 가로 (px)
      height: 이미지 세로 (px)
    반환: 예상 이미지 토큰 수 (정수, 반올림)
    - 실제 값은 서버가 이미지를 칸 크기에 맞춰 다시 줄이는 규칙 때문에 조금 다름
    """
    # TODO(1): 이미지 토큰 수 ≈ (가로 ÷ 32) × (세로 ÷ 32)
    #   힌트: width, height = 이미지의 가로, 세로 (px)
    #         TOKEN_PX = 토큰 한 칸이 덮는 네모의 한 변 (32px)
    #         예) 640 x 896 → 가로 20칸 × 세로 28칸 = 560
    #   힌트: ① 가로 칸 수 = 가로 ÷ TOKEN_PX
    #         ② 세로 칸 수 = 세로 ÷ TOKEN_PX
    #         ③ 가로 칸 × 세로 칸을 정수로 반올림해 return
    #   힌트: 긴 변이 2배면 토큰은 4배로 늘어남 (640 x 896은 320 x 448의 4배)
    #         실제 값은 서버가 이미지를 칸 크기에 맞춰 다시 줄이는 규칙 때문에 조금 다름
    #   힌트: pyc ex01_vlm_image_qa_q.py --self-test가 덱 '이미지 한 장의 토큰 수 계산'과 대조
    #         640 x 896 → 560, 320 x 448 → 140
    #         출력이 560.0처럼 소수점이 붙어 나오면 정수가 아님 → 기본 실행의 해상도 스윕 출력에서 오류로 멈춤
    #         (round에 자릿수를 주면 소수를 돌려줌)
    columns = width / TOKEN_PX   # 가로 칸 수
    rows = height / TOKEN_PX     # 세로 칸 수
    return round(columns * rows)   # 자릿수 없이 round → 정수


def split_request_tokens(prompt_tokens, completion_tokens, text_tokens):
    """요청 한 건의 토큰을 글, 이미지, 출력 몫으로 나눔.

    입력
      prompt_tokens: 서버가 센 프롬프트 토큰 수 (글 + 이미지)
      completion_tokens: 출력 토큰 수
      text_tokens: 글 몫 (이미지 없이 같은 질문만 보냈을 때의 prompt_tokens)
    반환: dict
      text: 글 몫
      image: 이미지 몫 = prompt_tokens − 글 몫
      output: 출력 몫
      total: 요청 토큰 = 글 + 이미지 + 출력
    """
    # TODO(2): 요청 토큰 = 글 + 이미지 + 출력
    #   힌트: prompt_tokens = 서버가 센 프롬프트 토큰 수 (글 + 이미지)
    #         completion_tokens = 출력 토큰 수
    #         text_tokens = 글 몫 (이미지 없이 같은 질문만 보냈을 때의 prompt_tokens)
    #         예) prompt_tokens 128, text_tokens 28, completion_tokens 5 → 이미지 몫 100, 요청 토큰 133
    #   힌트: ① 이미지 몫 = 프롬프트 토큰 − 글 몫
    #         ② 요청 토큰 = 글 몫 + 이미지 몫 + 출력 토큰
    #         ③ 키가 text, image, output, total인 dict를 return (키 이름은 글자 그대로)
    #            text에는 글 몫, image에는 이미지 몫을 담음
    #            output에는 출력 토큰, total에는 요청 토큰을 담음
    #   힌트: prompt_tokens는 글과 이미지를 합쳐 센 값 → 이미지 몫은 글 몫을 빼서 구함
    #         이미지 몫에는 이미지 시작, 끝 표시 토큰이 포함됨
    #   힌트: --self-test가 덱 '요청 한 건의 토큰 구성'과 대조
    #         글 3,000 + 이미지 4장 × 736 + 출력 200 → image 2944, total 6144
    image_tokens = prompt_tokens - text_tokens   # 프롬프트 = 글 + 이미지
    total = text_tokens + image_tokens + completion_tokens
    return {"text": text_tokens, "image": image_tokens,
            "output": completion_tokens, "total": total}


def ask_image(base_url, image, question, max_tokens):
    """이미지 1장과 질문을 VLM에 보냄.

    입력
      base_url: 서버 주소
      image: PIL 이미지
      question: 질문 글
      max_tokens: 답의 최대 토큰 수
    반환: serving_utils.chat의 결과 dict (text, prompt_tokens, completion_tokens, seconds 등)
    - temperature 0: 같은 질문에 늘 같은 답 (채점을 다시 해도 같은 값)
    """
    messages = mm.image_message(image, question)   # 이미지 + 질문 → OpenAI 호환 메시지
    return serving_utils.chat(base_url, messages, max_tokens, 0.0)


def mark(ok):
    """화면 출력용 표시: 맞으면 O, 틀리면 X.

    입력: ok: True / False
    반환: "O" 또는 "X"
    """
    if ok:
        return "O"
    return "X"


def run_qa(base_url, golden):
    """이미지 질문(image_qa)을 모두 보내고 채점.

    입력
      base_url: 서버 주소
      golden: data/golden.json 내용 (image_qa)
    반환: dict
      accuracy: 맞힌 문항 수 ÷ 문항 수
      rows: 문항마다 image, q, a, answer, hit
    """
    rows = []
    for item in golden["image_qa"]:
        image = mm.open_image(ax.data_path(item["image"]))
        image = mm.resize_long_edge(image, QA_EDGE)            # 긴 변 896으로 맞춤
        reply = ask_image(base_url, image, item["q"], QA_MAX_TOKENS)
        ok = mm.hit(reply["text"], item["a"])                  # 정답 후보가 답 안에 있나
        row = {"image": item["image"], "q": item["q"], "a": item["a"],
               "answer": reply["text"], "hit": ok}
        rows.append(row)
        # [:50] = 앞에서 50글자만 (화면이 넘치지 않게), :14s와 :50s = 14칸, 50칸에 맞춰 글자를 찍음
        print(f"  [{mark(ok)}] {item['image']:14s} {item['q'][:50]:50s} -> {reply['text'][:30]}")
    n_hit = 0
    for row in rows:                                           # 맞힌 문항 수
        if row["hit"]:
            n_hit = n_hit + 1
    return {"accuracy": n_hit / len(rows), "rows": rows}


def run_sweep(base_url, golden):
    """같은 이미지를 긴 변 5가지로 바꿔 보내며 토큰 수, 지연, 판독을 기록.

    입력
      base_url: 서버 주소
      golden: data/golden.json 내용 (resolution_probe)
    반환: dict
      text_tokens: 글 몫
      rows: 긴 변마다 edge, prompt_tokens, latency_s, answer, hit, expected_image_tokens,
            image_tokens, output_tokens, request_tokens
    """
    probe = golden["resolution_probe"]
    base = mm.open_image(ax.data_path(probe["image"]))
    # 글 몫: 이미지 없이 같은 질문만 보내 프롬프트 토큰 수를 잼
    text_reply = serving_utils.chat(base_url, mm.text_message(probe["q"]), 1, 0.0)
    text_tokens = text_reply["prompt_tokens"]
    print(f"  글 몫 = {text_tokens} 토큰")
    rows = []
    for edge in EDGES:
        image = mm.resize_long_edge(base, edge)
        size = mm.image_size(image)
        reply = ask_image(base_url, image, probe["q"], SWEEP_MAX_TOKENS)
        expected = expected_image_tokens(size["width"], size["height"])   # TODO(1)
        parts = split_request_tokens(reply["prompt_tokens"], reply["completion_tokens"],
                                     text_tokens)                       # TODO(2)
        row = {"edge": edge, "prompt_tokens": reply["prompt_tokens"],
               "latency_s": round(reply["seconds"], 3),
               "answer": reply["text"], "hit": mm.hit(reply["text"], probe["a"]),
               "expected_image_tokens": expected, "image_tokens": parts["image"],
               "output_tokens": parts["output"], "request_tokens": parts["total"]}
        rows.append(row)
        # :5d = 5칸 정수, :.2f = 소수 둘째 자리
        print(f"  edge={edge:5d} prompt={row['prompt_tokens']:5d} image={parts['image']:5d} "
              f"expected={expected:5d} lat={reply['seconds']:.2f}s "
              f"hit={mark(row['hit'])} ans={reply['text']}")
    return {"text_tokens": text_tokens, "rows": rows}


# ---------- --self-test: 손계산과 대조 (GPU 없이) ----------
def self_test():
    """TODO(1), (2)를 덱의 손계산 예와 대조.

    입력: 없음
    반환: 없음 (값이 다르면 assert에서 멈춤)
    """
    # 덱 '이미지 한 장의 토큰 수 계산': A4 스캔을 긴 변 896으로 → 640 × 896 → 20칸 × 28칸
    a4_896 = expected_image_tokens(640, 896)                   # TODO(1)
    a4_448 = expected_image_tokens(320, 448)                   # 긴 변을 절반으로
    a4_1024 = expected_image_tokens(736, 1024)                 # 긴 변 1024 → 23칸 × 32칸
    print(f"[self-test] TODO(1) 640x896 → {a4_896}, 320x448 → {a4_448}, 736x1024 → {a4_1024}")
    # assert 조건, "메시지": 조건이 거짓이면 메시지를 보이며 멈춤
    assert a4_896 == 560, "640 × 896은 (640 ÷ 32) × (896 ÷ 32) = 20 × 28 = 560"
    assert a4_448 == 140, "320 × 448은 10 × 14 = 140"
    assert a4_896 == 4 * a4_448, "긴 변이 2배면 토큰은 4배"
    assert a4_1024 == 736, "736 × 1024는 23 × 32 = 736"
    # 560.0 == 560도 참이라 위 assert는 소수를 가리지 못함 → 글로 바꿔 한 번 더 견줌
    # str(값) = 값을 글로 바꿈 (정수 560은 "560", 소수 560.0은 "560.0")
    assert str(a4_896) == "560", "정수로 반올림해 돌려줘야 함 (560.0처럼 소수점이 붙으면 기본 실행 출력에서 멈춤)"
    # 덱 '요청 한 건의 토큰 구성': 글 3,000 + 이미지 4장 × 736 + 출력 200
    parts = split_request_tokens(3000 + 4 * 736, 200, 3000)    # TODO(2)
    print(f"[self-test] TODO(2) {parts}")
    assert parts["image"] == 2944, "이미지 몫 4 × 736 = 2,944"
    assert parts["total"] == 6144, "요청 토큰 3,000 + 2,944 + 200 = 6,144"
    small = split_request_tokens(128, 5, 28)                   # 프롬프트 128, 글 몫 28
    assert small["image"] == 100, "이미지 몫 128 − 28 = 100"
    assert small["total"] == 133, "요청 토큰 28 + 100 + 5 = 133"
    print("[PASS] ex01 self-test")


# ---------- wrapper 이름표 ----------
# 실제 동작
#   setup_: 준비
#   run_: 실행
#   save_: 저장
# 디버깅
#   debug_: 검증
def main():
    """실행 인자에 따라 self-test 또는 전체 실행.

    입력: 없음 (실행 인자는 setup_args가 읽음)
    반환: 없음
    """
    args = setup_args()
    if args.self_test:
        self_test()
        return
    golden = ax.load_json(ax.data_path("golden.json"))
    server = setup_server()
    print(f"[1] 이미지 질문 {len(golden['image_qa'])}문항")
    qa = run_qa(server["base_url"], golden)
    print(f"  accuracy = {qa['accuracy']:.2f}")
    print("[2] 해상도 스윕")
    sweep = run_sweep(server["base_url"], golden)              # TODO(1), (2)
    serving_utils.stop_server(server)
    save_results(qa, sweep)
    debug_check(qa, sweep["rows"])


def setup_args():
    """실행 인자 읽기: --self-test (GPU 없이 손계산 대조만).

    입력: 없음
    반환: 실행 인자 (args.self_test)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def setup_server():
    """VLM 서버(모델 + mmproj)를 켬.

    입력: 없음
    반환: 서버 정보 dict (base_url, model, mmproj, startup_sec 등)
    """
    server = serving_utils.start_llm_server("ex01_llm.log")
    print(f"[0] 서버 준비 {server['startup_sec']:.1f}초, 모델 {server['model']}, "
          f"mmproj {server['mmproj']}")
    return server


def save_results(qa, sweep):
    """결과를 JSON으로 저장.

    입력
      qa: run_qa의 반환값
      sweep: run_sweep의 반환값
    반환: 없음
    """
    result = {"qa": qa, "text_tokens": sweep["text_tokens"], "sweep": sweep["rows"]}
    ax.save_json(result, ax.result_path("ex01_image_qa.json"))


def debug_check(qa, rows):
    """결과 확인 → [PASS] 출력.

    입력
      qa: run_qa의 반환값
      rows: run_sweep의 rows
    반환: 없음 (기준에 못 미치면 assert에서 멈춤)

    - 이미지 질문 정확도 0.5 이상
    - 긴 변이 커지면 프롬프트 토큰이 늘어남
    - 이미지 몫이 예상 이미지 토큰(32px 네모 수)과 20% 안으로 맞음
    - 긴 변 448 이상에서 판독이 2번 이상 맞음
    """
    assert qa["accuracy"] >= 0.5, "이미지 질문 정확도가 0.5 미만 (서버 로그, mmproj 확인)"
    # [-1] = 마지막 원소 (가장 긴 변의 기록)
    assert rows[-1]["prompt_tokens"] > rows[0]["prompt_tokens"], "긴 변이 크면 토큰도 많아야 함"
    for row in rows:
        gap = abs(row["image_tokens"] - row["expected_image_tokens"])
        assert gap <= 0.2 * row["expected_image_tokens"], f"긴 변 {row['edge']} 이미지 몫이 예상과 다름"
    n_hit = 0
    for row in rows:
        if row["edge"] >= 448 and row["hit"]:
            n_hit = n_hit + 1
    assert n_hit >= 2, "긴 변 448 이상에서 판독이 2번 이상 맞아야 함"
    print("[PASS] ex01")


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 main()을 부름
    main()
