# 02 추론원리와 양자화 — Linux(RunPod 개인 Pod) 실행 안내

대상: RunPod 개인 Pod 24GB 이상 GPU, Ubuntu, 드라이버 CUDA 12.8+, 작업 폴더 `/workspace` (글로벌 볼륨 · 코드·결과·llama.cpp 빌드가 남음). venv·모델은 `/root`에 두며 Pod를 끄면 사라짐(5절).

## 1. 준비
교재 zip을 `/workspace/ax_courses`에 푼 상태에서 실행(`00_사전_환경구성_복사용.md` 2-4). Pod를 새로 켤 때마다 다시 실행.
```bash
bash /workspace/ax_courses/_shared/pod_setup_uv_linux.sh   # venv·pyc·HF_HOME 구성 + llama.cpp 확인·빌드
```
- `--no-llama`를 붙이지 않음(1회와 다름) · ex01·ex01b·ex03이 llama.cpp 도구를 씀
- llama.cpp b11583 CUDA 빌드: 처음 한 번만(vCPU 수에 따라 수십 분 걸릴 수 있음) · 다음 Pod부터는 확인·풀기만(수십 초)
  - 볼륨에서 빌드·실행이 되면 `/workspace/llama.cpp`에 빌드
  - 글로벌 볼륨처럼 rename·실행 권한이 안 되면 `/root/llama.cpp`(컨테이너 디스크)에 빌드하고 볼륨에 사본 `/workspace/llama.cpp-b11583-build.tar.gz`를 남김
- 설치 후 `cat /workspace/setup_status.txt`로 확인: `[실패]` 줄 없음 · `llama` 줄이 `[OK]`

기호 풀이: venv: 파이썬 가상환경 · pyc: venv의 python 단축 명령 · HF_HOME: 모델 캐시 위치 · vCPU: Pod에 할당된 CPU 코어 수 · tar.gz: 압축 묶음 파일

패키지 목록은 0~3회 공통(이 폴더의 `pyproject.toml`·`uv.lock`과 같음 · 지우거나 고치지 말 것). `[실패]`가 없으면 설치 내용을 터미널에 적용하고 이동.
```bash
source ~/.bashrc                   # 터미널을 새로 열 때는 자동 적용
cd /workspace/ax_courses/week2_3   # 영문 경로(비ASCII 경로 금지)
echo $HF_HOME                      # /root/hf 가 나와야 함
```

## 2. 모델 사전 다운로드
글로벌 볼륨은 파일 잠금·rename을 지원하지 않아 모델을 `/root/hf`(컨테이너 디스크)에 받음. Pod를 끄면 사라지므로 새로 켤 때마다 다시 실행.
```bash
pyc tools_fetch.py   # 모델 3개 · 이미 받은 파일은 재사용 · 경로·크기 출력
```
같은 내용의 `hf download` 명령(둘 중 하나만 실행):
```bash
hf download unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf                # 2.74GB · ex01·ex01b·ex03
hf download unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf  # 13.2GB · ex03
hf download Qwen/Qwen3.5-0.8B                                             # 1.77GB · ex02 (safetensors 원본 전체)
```
- 받는 양: 합 17.7GB → 컨테이너 디스크 여유 18GB 이상 필요 · 확인: `df -h /root` 또는 `setup_status.txt`의 '컨테이너 디스크 여유'
- 여유가 모자라면 강사에게 알림(Container Disk 확장) · `ex00_env_check.py`도 디스크 여유를 점검

기호 풀이: GGUF: llama.cpp 모델 파일 형식 · Q4_K_M · UD-IQ3_XXS: 양자화 방식 이름(UD: unsloth 동적 레시피) · safetensors: HF 원본 가중치 파일 형식 · HF: Hugging Face · GB: 10^9바이트

## 3. 실행 순서
```bash
pyc ex00_env_check.py                  # GPU·llama.cpp·모델 3개·디스크 점검 → 마지막 부분 "PASS": true
# M3 실습 1·1b·2·3
pyc ex01_llama_server_q.py
pyc ex01b_prompt_q.py --dry-run        # 서버 없이 프롬프트·문항만 출력(TODO 1·2·3·5 채운 뒤)
pyc ex01b_prompt_q.py
pyc ex02_sampler_q.py
pyc ex03_dense_vs_moe_q.py --dry-run   # 모델·GPU 없이 예측표만(TODO 1 채운 뒤)
pyc ex03_dense_vs_moe_q.py
```

| 순서 | 파일 | 대응 슬라이드 | 산출물 |
|---|---|---|---|
| 0 | ex00_env_check.py | M3 llama.cpp 실행 파일 6종 · 파일명으로 읽는 모델 스펙 | (화면 출력) |
| 1 | ex01_llama_server_q.py | M3 실습 1 llama-server로 GGUF 모델 구동 | results/ex01_server.json |
| 2 | ex01b_prompt_q.py | M3 실습 1b 프롬프트 설계 3실험 | results/ex01b_prompt.md |
| 3 | ex02_sampler_q.py | M3 실습 2 샘플러 직접 구현 · 파라미터별 출력 비교 | results/ex02_sampler.json · ex02_filter_candidates.png |
| 4 | ex03_dense_vs_moe_q.py | M3 실습 3 Dense vs MoE 예측과 측정 | results/ex03_dense_vs_moe.json |

- 선택 옵션
  - ex03 `--dry-run` 결과: results/ex03_dense_vs_moe_dryrun.json(본 실행 결과와 따로 저장)
  - ex03 `--oom-demo`: 4B를 `-c 262144`로 일부러 기동 → OOM 메시지를 results/logs/ex03_oom.log에 남김
- 로그: results/logs (llama-server 기동 로그)

기호 풀이: TODO: 직접 채울 코드 자리 · Dense: 모든 파라미터를 쓰는 구조 · MoE: 토큰마다 일부 전문가만 켜는 구조 · OOM: 메모리 부족 · `-c`: 컨텍스트 길이(토큰)

## 4. 24GB 이상 참고
- 모델 파일 크기: 4B Q4_K_M 2.74GB · 0.8B bf16 2GB 미만 · 35B-A3B UD-IQ3_XXS 13.2GB → 24GB에서 하나씩 단독 적재(KV·버퍼 포함)
- llama-server는 한 번에 하나(:8091) · :8091이 사용 중이면 :8092~:8191 중 빈 포트로 자동 이동(실행 로그의 [안내] 줄)
  - ex01: 측정 후 서버를 닫음 · ex01b: :8091 서버가 있으면 재사용, 없으면 같은 설정으로 띄우고 닫음 · ex03: 모델을 하나씩 띄우고 닫음
  - 중간에 멈춰 서버가 남으면 `pkill -f llama-server` 후 `nvidia-smi`로 메모리 확인(ex00: 시작 전 사용량 1,000MiB 초과 시 경고)
- ex00 기준: VRAM 20,000MiB 초과(24GB급) · sm_86/89/90/120 밖은 경고만

기호 풀이: MiB: 2^20바이트 · KV: 이전 토큰의 키·값 캐시 · 35B-A3B: 전체 350억 · 토큰당 활성 30억 파라미터 · bf16: 16비트 부동소수 · sm_XX: GPU 아키텍처 번호(compute capability) · :8091: llama-server 포트

## 5. 수업 종료 · 다음 수업
- 코드·결과: `/workspace/ax_courses`(글로벌 볼륨)에 남음 · 별도 저장 불필요
- llama.cpp: 볼륨의 `/workspace/llama.cpp` 또는 사본 `/workspace/llama.cpp-b11583-build.tar.gz`가 남음 → 다음 Pod부터 pod_setup이 빌드 없이 확인·풀기만
- venv·`pyc`·모델: Pod를 끄면 사라짐 → 다음 수업은 1·2절부터 다시 실행
- 교재 zip은 다시 풀지 않음(고친 `_q.py`를 덮어씀)
- 내 PC로 받기: VS Code 탐색기에서 파일 우클릭 → Download
