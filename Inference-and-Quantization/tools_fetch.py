"""사전 준비: 2회 앞부분(ex01~ex03) 실습 모델 3개(GGUF 2개·Qwen3.5-0.8B 원본) 다운로드 (Pod를 켤 때마다 실행)."""
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
import axlab_common as ax
total = 0
for key in ["qwen35_4b_q4km", "qwen36_35b_a3b_iq3"]:  # ex01·ex01b·ex03 GGUF (MODELS의 나머지 2개는 이번 실습에서 안 씀)
    p = Path(hf_hub_download(*ax.MODELS[key]))         # 캐시에 있으면 받지 않고 경로만
    total += p.stat().st_size
    print(key, p, f"{p.stat().st_size/1e9:.2f} GB")
p = Path(snapshot_download(ax.HF_BASE))                # ex02: safetensors 원본 전체
size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
total += size
print(ax.HF_BASE, p, f"{size/1e9:.2f} GB")
print(f"합 {total/1e9:.2f} GB")
