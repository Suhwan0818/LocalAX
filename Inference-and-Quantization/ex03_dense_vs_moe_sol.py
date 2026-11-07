"""ex03 Dense vs MoE 예측과 측정 (M3 실습 3, 정답)

- 대응 슬라이드: M3 실습 3 · 'MoE 예측표 · VRAM과 속도' · '모델별 KV 크기 · ctx별 표' · '계산 vs 실측 대조'
                · 'GPU별 디코드 상한' · '상한 vs 실측 대조' · '검증 포인트 · OOM 진단 순서'

학습 목표
- 같은 GPU · 같은 ctx에서 Dense 4B(Q4_K_M) vs 하이브리드 MoE 35B-A3B(UD-IQ3_XXS) 비교
- 예측 먼저: 파일 크기 · 활성 파라미터로 VRAM · 디코드 TPS 상한(roofline)을 표에 적음
- 측정: llama-bench pp512 · tg128, llama-server(ctx 8192) 로그 KV size 줄 · nvidia-smi 전후 차
- 비교: 상한 대비 달성률 = 실측 tg128 ÷ (대역폭 ÷ 토큰당 읽는 바이트)

수식(슬라이드): 상한 TPS = 대역폭 ÷ 토큰당 읽는 바이트
  Dense: 토큰당 읽는 바이트 ≈ 파일 크기(KV는 작아 무시) · 4090 1,008 GB/s ÷ 2.74 GB ≈ 368
  MoE  : 토큰당 읽는 바이트 ≈ 파일 크기 × (활성 3B ÷ 전체 35B) — 공유 층·라우터를 무시한 하한 추정
         13.1 GB × 3/35 ≈ 1.1 GB → 4090 상한 약 900 tok/s · 'MoE 예측표 · VRAM과 속도'의 약 1.2~1.5 GB(상한 600+)는
         어텐션 등 고비트 텐서 몫까지 더한 값이라 이 하한보다 큼

TODO (q에서 비우는 곳 4개 · 서버 기동 · 대역폭 표 · OOM 데모 · 출력 · 검증은 제공)
- TODO(1) predict: [예측] 토큰당 읽는 GB · 상한 TPS · KV · VRAM
- TODO(2) bench: llama-bench pp512 · tg128 실행 · JSON 파싱
- TODO(3) server_vram: VRAM 전후 차 · 로그 KV 줄
- TODO(4) run_predict_and_measure: 상한 대비 달성률
- --dry-run은 TODO(1)만 씀 → 모델 · GPU 없이 예측표부터 확인

실행: pyc ex03_dense_vs_moe_sol.py
      pyc ex03_dense_vs_moe_sol.py --dry-run   # 모델·GPU 없이 예측표만
      --oom-demo : 4B를 -c 262144로 일부러 기동해 OOM 메시지를 로그로 남김(선택)
반드시 한 번에 모델 하나만(GPU 락) — 이 파일은 모델을 순서대로 하나씩 띄우고 닫음
산출: results/ex03_dense_vs_moe.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import axlab_common as ax

PORT = 8091
CTX = 8192
# 모델 키, 표시 이름, 종류, 전체 파라미터(B), 활성 파라미터(B), KV/토큰(KiB · '모델별 KV 크기 · ctx별 표')
MODELS = [
    ("qwen35_4b_q4km", "Qwen3.5-4B Q4_K_M", "Dense", 4.0, 4.0, 32),
    ("qwen36_35b_a3b_iq3", "Qwen3.6-35B-A3B UD-IQ3_XXS", "MoE", 35.0, 3.0, 20),
]
# 메모리 대역폭(GB/s) — 이름 일부로 매칭, 없으면 --bw로 지정
# dict 순서대로 매칭하므로 긴 이름이 먼저 와야 함("A4000"이 "A40"보다 · "L40S" · "L40"이 "L4"보다 앞)
BANDWIDTH = {"4090": 1008, "5060 Ti": 448, "3090": 936, "A5000": 768,
             "A4000": 448, "A40": 696, "L40S": 864, "L40": 864, "L4": 300, "A6000": 768,
             "5090": 1792, "4080": 717}
CUDA_CTX_MIB = 400  # 버퍼 · 로짓 · CUDA 대략값('계산 vs 실측 대조' 표)


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    except Exception:
        return "unknown"


def predict(file_gb: float, total_b: float, active_b: float, kv_kib: int, bw: float) -> dict:
    """[예측] 실행 전에 적는 값."""
    # TODO-BEGIN(1): [예측] 실행 전에 토큰당 읽는 GB · 디코드 상한 TPS · KV MiB · VRAM 예측 MiB 계산
    read_gb = file_gb * (active_b / total_b)
    kv_mib = kv_kib * CTX / 1024
    return {"read_gb_per_token": round(read_gb, 3),
            "tps_upper": round(bw / read_gb, 1),
            "vram_pred_mib": round(file_gb * 1e9 / 2**20 + kv_mib + CUDA_CTX_MIB),  # GB→MiB
            "kv_pred_mib": round(kv_mib)}
    # TODO-END


def bench(model: str) -> dict:
    """llama-bench pp512 · tg128 (JSON 출력 파싱)."""
    # TODO-BEGIN(2): llama-bench로 pp512 · tg128 측정 → JSON 출력의 행별 avg_ts(tok/s)를 dict로
    out = ax.run([ax.tool("llama-bench"), "-m", model, "-p", "512", "-n", "128", "-ngl", "99",
                  "-o", "json"], log_file=ax.RESULTS / "logs" / f"ex03_bench_{Path(model).stem}.log")
    js = json.loads(out[out.index("["): out.rindex("]") + 1])
    res = {}
    for r in js:
        key = "tg128"  # 생성 측정 행
        if r.get("n_prompt") == 512 and not r.get("n_gen"):  # 프롬프트 512만 있고 생성 없음 → 프리필 측정 행
            key = "pp512"
        res[key] = round(r["avg_ts"], 1)
    return res
    # TODO-END


def server_vram(model: str, log_name: str) -> dict:
    # TODO-BEGIN(3): ctx 8192로 서버를 띄워 VRAM 전후 차와 로그의 KV 크기 줄을 모음
    with ax.llama_server(model, port=PORT, ctx=CTX, log_name=log_name) as srv:
        delta = srv["vram_after_load"] - srv["vram_before"]
    log = (ax.RESULTS / "logs" / log_name).read_text(encoding="utf-8", errors="replace")
    kv_lines = []
    for ln in log.splitlines():  # 서버 로그에서 KV 크기 줄만 모으기
        if re.search(r"KV self size|kv_size|KV buffer size|cells", ln):
            kv_lines.append(ln.strip())
    return {"vram_delta_mib": delta, "kv_log_lines": kv_lines[:6]}
    # TODO-END


def oom_demo(model: str) -> str:
    try:
        with ax.llama_server(model, port=PORT, ctx=262144, log_name="ex03_oom.log"):
            return "기동 성공(OOM 안 남 — GPU가 큼)"
    except Exception as e:  # 서버가 죽으면 health 대기에서 타임아웃
        log = (ax.RESULTS / "logs" / "ex03_oom.log").read_text(encoding="utf-8", errors="replace")
        hits = []
        for ln in log.splitlines():  # OOM 관련 줄만 모으기
            if re.search(r"out of memory|failed to allocate|OOM", ln, re.I):
                hits.append(ln)
        return hits[0] if hits else f"기동 실패: {e}"


# ---------- wrapper 이름표 ----------
# 실제 동작: setup_ 준비 · run_ 실행 · save_ 저장
# 디버깅·로그·시각화: debug_ 검증 · log_ 화면 출력 · viz_ 그래프
def main() -> None:
    args = setup_args()
    setup_dirs()
    gname, bw = setup_gpu_bandwidth(args)
    log_gpu_bandwidth(gname, bw)
    rows = run_predict_and_measure(args, bw) #TODO(1,2,3,4)
    log_report(rows)
    res = run_build_results(gname, bw, rows)
    run_oom_demo(args, res)
    out = save_results(args, res)
    debug_check_results(args, rows, out)


def setup_args() -> argparse.Namespace:
    """실행 인자 읽기"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--bw", type=float, help="메모리 대역폭 GB/s(자동 감지 덮어쓰기)")
    ap.add_argument("--oom-demo", action="store_true")
    args = ap.parse_args()
    return args


def setup_dirs() -> None:
    """results · logs · work 폴더 준비"""
    ax.ensure_dirs()


def setup_gpu_bandwidth(args) -> tuple:
    """GPU 이름 확인 → 메모리 대역폭 결정 (--bw 우선 · 없으면 표 조회)"""
    gname = gpu_name()
    bw = args.bw
    if not bw:  # --bw 없으면 GPU 이름으로 대역폭 표 조회
        bw = 1008  # 표에 없으면 4090 값
        for k, v in BANDWIDTH.items():  # 표 순서대로 보다가 처음 맞는 이름에서 멈춤
            if k in gname:
                bw = v
                break
    return gname, bw


def log_gpu_bandwidth(gname, bw) -> None:
    """GPU 이름 · 상한 계산용 대역폭 출력"""
    print(f"GPU: {gname} · 대역폭 {bw} GB/s (상한 계산용)")


def run_predict_and_measure(args, bw) -> list:
    """모델별 예측 → (--dry-run 아니면) bench · 서버 VRAM 측정 · 달성률 계산"""
    rows = []
    for key, name, kind, total_b, active_b, kv_kib in MODELS:
        if args.dry_run:
            file_gb = {"qwen35_4b_q4km": 2.74, "qwen36_35b_a3b_iq3": 13.1}[key]  # 'MoE 예측표 · VRAM과 속도'의 파일 크기
            path = None
        else:
            path = ax.model_path(key)
            file_gb = os.path.getsize(path) / 1e9
        row = {"model": name, "kind": kind, "file_gb": round(file_gb, 2),
               "params_total_b": total_b, "params_active_b": active_b, "kv_kib_per_token": kv_kib,
               "pred": predict(file_gb, total_b, active_b, kv_kib, bw)} #TODO(1)
        if path:
            row["bench"] = bench(path) #TODO(2)
            row.update(server_vram(path, f"ex03_server_{kind.lower()}.log")) #TODO(3)
            # TODO-BEGIN(4): 상한 대비 달성률(%) = 실측 tg128 ÷ 예측 상한 × 100
            tg = row["bench"].get("tg128", 0)
            row["achieved_pct"] = round(100 * tg / row["pred"]["tps_upper"], 1)
            # TODO-END
        rows.append(row)
    return rows


def log_report(rows) -> None:
    """모델별 예측 · 실측 비교표 · 읽는 법 출력"""
    print("\n모델 | 파일 GB | VRAM 예측/실측 MiB | pp512 | tg128 | 상한 | 달성률")
    for r in rows:
        b = r.get("bench", {})
        print(f"{r['model']} | {r['file_gb']} | {r['pred']['vram_pred_mib']}/{r.get('vram_delta_mib', '-')} | "
              f"{b.get('pp512', '-')} | {b.get('tg128', '-')} | {r['pred']['tps_upper']} | "
              f"{r.get('achieved_pct', '-')}%")
    print("읽는 법: MoE는 VRAM이 크지만 디코드 tok/s는 Dense 4B와 비슷하거나 빠를 수 있음(활성 3B).\n"
          "        MoE 달성률이 낮게 나오면 전문가별 작은 행렬곱 · 라우팅 · IQ3 역양자화 비용을 의심.")


def run_build_results(gname, bw, rows) -> dict:
    """GPU · 대역폭 · ctx · 모델별 행을 결과 dict로 묶기"""
    res = {"gpu": gname, "bandwidth_gbs": bw, "ctx": CTX, "rows": rows}
    return res


def run_oom_demo(args, res) -> None:
    """--oom-demo일 때만 4B를 큰 ctx로 기동 → 결과 메시지 기록"""
    if args.oom_demo and not args.dry_run:
        res["oom_demo"] = oom_demo(ax.model_path(MODELS[0][0]))
        log_oom_demo(res)


def log_oom_demo(res) -> None:
    """OOM 데모 결과 출력"""
    print("OOM 데모:", res["oom_demo"])


def save_results(args, res) -> Path:
    """결과 json 저장 (--dry-run이면 파일 이름 따로)"""
    out = ax.RESULTS / "ex03_dense_vs_moe.json"
    if args.dry_run:  # 예측만 한 실행은 파일 이름을 따로
        out = ax.RESULTS / "ex03_dense_vs_moe_dryrun.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def debug_check_results(args, rows, out) -> None:
    """파일 크기 · 토큰당 읽기 · 실측값 assert + [PASS] 출력"""
    # 검증: 구조 · 구성상 사실만 단정(속도 우열은 기록만)
    assert rows[1]["file_gb"] > rows[0]["file_gb"], "MoE 파일이 Dense 4B보다 커야 함"
    assert rows[1]["pred"]["read_gb_per_token"] < rows[0]["pred"]["read_gb_per_token"], "MoE 토큰당 읽기 바이트가 더 작아야 함"
    if not args.dry_run:
        for r in rows:  # 모델마다 tg128 실측값이 있어야 함
            assert r["bench"].get("tg128", 0) > 0
        assert rows[1]["vram_delta_mib"] > rows[0]["vram_delta_mib"], "VRAM은 MoE가 커야 함"
        print("기록: tg128 MoE/Dense =", round(rows[1]["bench"]["tg128"] / rows[0]["bench"]["tg128"], 2), "(단정하지 않음)")
    print(f"[PASS] ex03 통과 → {out.relative_to(ax.ROOT)}")


if __name__ == "__main__":
    main()
