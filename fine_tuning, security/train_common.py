"""수업 7 실습 학습 도우미: 모델과 토크나이저 올리기, 챗 템플릿, 손실 마스킹, 생성, 평가, LoRA 학습, GRPO 학습, 어댑터 합치기

- 실습 파일은 이 모듈을 train이라는 이름으로 불러 씀: import train_common as train
- 학생 모델: Qwen/Qwen3.5-0.8B (환경 변수 AX_BASE_MODEL로 바꿀 수 있음)
  - transformers로 GPU에 올림(bf16 또는 4비트)
  - 학습은 LoRA 어댑터만: 원래 가중치는 얼리고 작은 행렬만 학습 → 결과는 어댑터 폴더 하나
- 티켓 데이터, 챗 메시지, 채점은 ticket_common.py (이 모듈은 그 결과에 모델을 붙임)
- GPU 메모리 상한
  - 이 모듈이 모델을 올릴 때 한 프로세스가 잡을 수 있는 GPU 메모리를 9 GiB로 묶음
    (환경 변수 AX_GPU_LIMIT_GIB로 바꿀 수 있음)
  - 학습 중에는 LLM 서버(llama-server)를 켜 두지 않음: 한 번에 GPU 작업 하나
- 약속
  - 경로는 모두 문자열
  - 값을 여러 개 돌려줄 때는 dict 하나
  - 모델을 다 썼으면 변수에 None을 넣고 free_gpu()를 불러 GPU 메모리를 돌려줌

기호
  LoRA: 원래 가중치 W는 그대로 두고 작은 행렬 A, B만 학습해 W + (alpha ÷ r) × B × A 로 쓰는 방식
  r: LoRA 행렬의 랭크(작을수록 학습 파라미터가 적음)
  alpha: LoRA 결과에 곱하는 크기 조절 값(실제 배율 = alpha ÷ r)
  QLoRA: 원래 가중치를 4비트로 줄여 올리고 그 위에 LoRA를 학습하는 방식
  NF4: QLoRA가 쓰는 4비트 양자화 방식(정규분포에 맞춘 16개 눈금)
  bf16: 16비트 부동소수점(bfloat16)
  어댑터: LoRA로 학습한 가중치 묶음(폴더 하나)
  SFT: 지도 미세조정(질문과 정답 쌍으로 학습)
  GRPO: 답을 여러 개 뽑아 보상이 평균보다 높은 답 쪽으로 모델을 미는 강화학습 방식
        (Group Relative Policy Optimization)
  보상(reward): 답 하나에 매기는 점수
  KL: 학습 전 모델의 답 분포에서 얼마나 멀어졌는지 재는 값
  beta: GRPO 손실에서 KL 항에 곱하는 값(클수록 원래 모델에서 덜 벗어남)
  labels: 손실을 계산할 정답 토큰 줄(input_ids와 길이가 같음)
  IGNORE(−100): labels에서 손실 계산에 넣지 않는 칸의 표시
  eval_loss: 검증 데이터로 잰 손실
  PPL: perplexity, exp(평균 손실) — 글을 얼마나 잘 예측하는지(낮을수록 잘 예측)
  lr: 학습률
  epoch: 학습 데이터 전체를 한 번 도는 것
  step: 가중치를 한 번 고치는 것(배치 하나)
  seed: 난수의 출발값
  GiB: 2^30바이트
자가 점검: pyc train_common.py   (토크나이저만 올려 마스킹과 프롬프트를 확인, GPU 불필요)
"""

import gc
import math
import os
import time

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainingArguments)
from trl import GRPOConfig, GRPOTrainer

import axlab_common as ax
import serving_utils
import ticket_common as tickets

BASE_MODEL = serving_utils.STUDENT_REPO   # 학생 모델의 HF 저장소 이름
IGNORE = -100                             # labels에서 손실에 넣지 않는 칸의 표시
MAX_LEN = 256                             # 샘플 하나의 최대 토큰 수(넘으면 뒤를 자름)
# LoRA를 붙일 층 이름: 어텐션의 q, k, v, o 투영과 MLP의 세 층
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GPU_LIMIT_GIB = float(ax.env_or_default("AX_GPU_LIMIT_GIB", "9"))   # 프로세스의 GPU 메모리 상한
# 모듈 안에서 함께 쓰는 값: 상한을 이미 걸었는지, 배치를 채울 패딩 토큰 id, GRPO 보상 함수들과 열 이름
STATE = {"limited": False, "pad_token_id": 0, "rewards": [], "columns": []}


# ---------- GPU 메모리 ----------
def limit_gpu_memory():
    """이 프로세스가 잡을 수 있는 GPU 메모리에 상한을 둠(모델을 올리는 함수가 부름).

    입력: 없음
    반환: 없음
    - 상한이 없으면 PyTorch가 한 번 쓴 메모리를 돌려주지 않고 계속 쌓아 GPU 전체를 잡을 수 있음
    - 상한 = GPU_LIMIT_GIB ÷ GPU 전체 크기 (GPU가 없으면 아무 일도 하지 않음)
    """
    if STATE["limited"] or not torch.cuda.is_available():
        return
    properties = torch.cuda.get_device_properties(0)
    total_gib = properties.total_memory / 1024 ** 3
    fraction = GPU_LIMIT_GIB / total_gib
    if fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(fraction)   # 전체의 이 비율까지만 씀
    STATE["limited"] = True


def reset_gpu_peak():
    """GPU 메모리 최대치 기록을 0으로 되돌림(재기 시작).

    입력: 없음
    반환: 없음
    """
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def gpu_peak_gib():
    """reset_gpu_peak 뒤로 이 프로세스의 텐서가 차지한 GPU 메모리의 최대치.

    입력: 없음
    반환: 최대치(GiB, 소수 둘째 자리까지), GPU가 없으면 0.0
    """
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)


def free_gpu():
    """더 쓰지 않는 모델이 잡고 있던 GPU 메모리를 돌려줌.

    입력: 없음
    반환: 없음
    - 부르기 전에 모델을 담은 변수에 None을 넣어 둠(예: model = None → train.free_gpu())
    """
    gc.collect()                      # 아무도 가리키지 않는 파이썬 객체를 치움
    if torch.cuda.is_available():
        torch.cuda.empty_cache()      # PyTorch가 쥐고 있던 빈 GPU 메모리를 돌려줌


# ---------- 토크나이저, 모델 ----------
def load_tokenizer(name=BASE_MODEL):
    """토크나이저를 올림.

    입력: name: HF 저장소 이름 또는 폴더 경로
    반환: 토크나이저
    - 패딩 토큰이 없는 모델이면 문장 끝 토큰을 패딩 토큰으로 씀
    """
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(name=BASE_MODEL, four_bit=False, adapter="", trainable=False):
    """모델을 GPU에 올림.

    입력
      name: HF 저장소 이름 또는 폴더 경로
      four_bit: True면 가중치를 4비트(NF4)로 줄여 올림, False면 bf16 그대로
      adapter: 덧붙일 어댑터 폴더 경로(""이면 원래 모델만)
      trainable: True면 덧붙인 어댑터를 이어서 학습할 수 있게 올림
    반환: 모델(학습하지 않는 평가 상태)
    """
    limit_gpu_memory()
    quantization = None
    if four_bit:
        # 4비트 설정: NF4 눈금, 계산은 bf16으로, 양자화에 쓴 상수도 한 번 더 양자화
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                          bnb_4bit_compute_dtype=torch.bfloat16,
                                          bnb_4bit_use_double_quant=True)
    # device_map={"": 0}: 모델 전체를 0번 GPU에 올림
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map={"": 0},
                                                 quantization_config=quantization)
    if adapter != "":
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    model.eval()                      # 평가 상태(드롭아웃 끔)
    return model


def count_parameters(model):
    """모델의 파라미터 수를 셈.

    입력: model: 모델
    반환: dict {"trainable": 학습되는 파라미터 수, "total": 전체 파라미터 수,
                "trainable_pct": 학습되는 비율(%)}
    - LoRA를 붙인 모델은 라이브러리가 세어 주는 값을 씀
      (4비트로 올린 가중치는 원소 여러 개가 한 칸에 묶여 있어, 원래 개수로 되돌려 세어 줌)
    """
    if hasattr(model, "get_nb_trainable_parameters"):   # LoRA를 붙인 모델에만 있는 함수
        counts = model.get_nb_trainable_parameters()    # (학습되는 수, 전체 수)
        trainable = counts[0]
        total = counts[1]
        return {"trainable": trainable, "total": total, "trainable_pct": 100 * trainable / total}
    trainable = 0
    total = 0
    for parameter in model.parameters():
        total = total + parameter.numel()        # numel = 그 텐서의 원소 수
        if parameter.requires_grad:              # 기울기를 계산하는 텐서 = 학습되는 것
            trainable = trainable + parameter.numel()
    return {"trainable": trainable, "total": total, "trainable_pct": 100 * trainable / total}


# ---------- 챗 템플릿, 토큰 ----------
def chat_prompt(tokenizer, messages):
    """메시지 리스트를 모델에 넣을 프롬프트 글로 바꿈(답이 시작될 자리까지).

    입력
      tokenizer: 토크나이저
      messages: 메시지 리스트(system, user)
    반환: 프롬프트 글 — 끝이 "<|im_start|>assistant\\n…"로 끝나 모델이 답을 이어 쓰게 됨
    - 생각(thinking) 출력은 끔
    """
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def chat_text(tokenizer, messages):
    """메시지 리스트 전체(답 포함)를 학습에 쓸 글로 바꿈.

    입력
      tokenizer: 토크나이저
      messages: 메시지 리스트(system, user, assistant)
    반환: 대화 전체 글 — chat_prompt(앞의 두 메시지)의 글로 시작하고 그 뒤에 답이 이어짐
    """
    return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)


def encode(tokenizer, text):
    """글을 토큰 id 리스트로 바꿈(특수 토큰을 따로 붙이지 않음).

    입력
      tokenizer: 토크나이저
      text: 글
    반환: 토큰 id(정수) 리스트
    """
    encoded = tokenizer(text, add_special_tokens=False)
    return encoded["input_ids"]


def decode(tokenizer, token_ids):
    """토큰 id 리스트를 글로 되돌림.

    입력
      tokenizer: 토크나이저
      token_ids: 토큰 id 리스트
    반환: 글
    """
    return tokenizer.decode(token_ids)


def tokenize_with_mask(tokenizer, messages, max_len=MAX_LEN):
    """대화 하나를 학습 샘플로 바꿈: 프롬프트 칸은 손실에서 빼고 답 칸만 학습 대상으로 둠.

    입력
      tokenizer: 토크나이저
      messages: 메시지 리스트(system, user, assistant)
      max_len: 최대 토큰 수(넘으면 뒤를 자름)
    반환: 샘플 dict
      input_ids: 대화 전체의 토큰 id 리스트
      attention_mask: 모두 1인 리스트(패딩이 아닌 칸)
      labels: input_ids와 같은 길이, 프롬프트 칸은 IGNORE(−100), 답 칸은 토큰 id 그대로
    """
    prompt_ids = encode(tokenizer, chat_prompt(tokenizer, messages[:-1]))   # 답 앞까지
    full_ids = encode(tokenizer, chat_text(tokenizer, messages))[:max_len]  # 대화 전체
    masked = min(len(prompt_ids), len(full_ids))    # 잘렸을 때도 길이가 넘지 않게
    labels = [IGNORE] * masked + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def pad_batch(batch):
    """샘플 여러 개를 길이가 같은 텐서 묶음으로 만듦(학습기가 배치마다 부름).

    입력: batch: 샘플 dict의 리스트(tokenize_with_mask의 결과)
    반환: dict {"input_ids", "attention_mask", "labels"} — 각각 (배치 크기, 가장 긴 길이) 텐서
    - 짧은 샘플은 오른쪽을 채움: input_ids는 패딩 토큰, attention_mask는 0, labels는 IGNORE
    """
    longest = 0
    for sample in batch:
        if len(sample["input_ids"]) > longest:
            longest = len(sample["input_ids"])
    input_ids = []
    attention_mask = []
    labels = []
    for sample in batch:
        missing = longest - len(sample["input_ids"])
        input_ids.append(sample["input_ids"] + [STATE["pad_token_id"]] * missing)
        attention_mask.append(sample["attention_mask"] + [0] * missing)   # 0 = 패딩 칸
        labels.append(sample["labels"] + [IGNORE] * missing)              # 손실에서 제외
    return {"input_ids": torch.tensor(input_ids), "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels)}


# ---------- 생성, 평가 ----------
def generate(model, tokenizer, prompts, max_new_tokens=48, batch_size=16):
    """프롬프트 여러 개에 대한 답을 생성(늘 가장 확률 높은 토큰을 고름).

    입력
      model: 모델
      tokenizer: 토크나이저
      prompts: 프롬프트 글 리스트(chat_prompt의 결과)
      max_new_tokens: 답의 최대 토큰 수
      batch_size: 한 번에 넣을 프롬프트 수
    반환: 답 글 리스트(prompts와 같은 순서, 프롬프트 부분은 뺀 것)
    """
    tokenizer.padding_side = "left"   # 생성할 때는 왼쪽을 채움(답이 프롬프트 바로 뒤에 붙게)
    answers = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        encoded = tokenizer(chunk, return_tensors="pt", padding=True)
        input_ids = encoded["input_ids"].to(model.device)             # (배치 크기, 프롬프트 길이)
        attention_mask = encoded["attention_mask"].to(model.device)
        # generate는 기울기를 계산하지 않음(생성만 하므로), do_sample=False = 늘 확률이 가장 높은 토큰
        output = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
        new_tokens = output[:, input_ids.shape[1]:]   # 프롬프트 길이 뒤쪽 = 새로 만든 토큰
        for text in tokenizer.batch_decode(new_tokens, skip_special_tokens=True):
            answers.append(text)
    return answers


def eval_domain(model, tokenizer, rows):
    """티켓 분류 정확도를 잼: 티켓마다 답을 생성해 정답과 견줌.

    입력
      model: 모델
      tokenizer: 토크나이저
      rows: 티켓 dict의 리스트(ticket, category, priority)
    반환: 지표 dict(tickets.score_predictions와 같음)
      n, json_valid, category_acc, priority_acc, exact_acc, sample_pred
    """
    prompts = []
    for row in rows:
        prompts.append(chat_prompt(tokenizer, tickets.to_messages(row)))
    preds = generate(model, tokenizer, prompts)
    return tickets.score_predictions(rows, preds)


def eval_general(model, tokenizer):
    """일반 능력을 잼: 일반 지식 20문항의 정답률과 일반 글의 PPL.

    입력
      model: 모델
      tokenizer: 토크나이저
    반환: dict
      general_qa_acc: 20문항 정답률(0~1)
      general_ppl: 일반 글(tickets.GENERAL_TEXT)의 PPL = exp(토큰당 평균 손실)
    - 학습 뒤에 두 값이 크게 나빠지면 원래 알던 것을 잊은 것(망각)
    """
    prompts = []
    for question in tickets.general_questions():   # 질문만 user 메시지로(system 없음)
        prompts.append(chat_prompt(tokenizer, [{"role": "user", "content": question}]))
    preds = generate(model, tokenizer, prompts, 24)
    accuracy = tickets.score_general(preds)
    encoded = tokenizer(tickets.GENERAL_TEXT, return_tensors="pt")
    input_ids = encoded["input_ids"].to(model.device)
    torch.set_grad_enabled(False)     # 기울기 계산을 끔(손실 값만 보므로)
    try:
        output = model(input_ids=input_ids, labels=input_ids)   # labels를 주면 손실까지 계산해 줌
    finally:
        torch.set_grad_enabled(True)  # 오류가 나도 다시 켜 둠(뒤에 학습을 할 수 있게)
    loss = output.loss.item()         # .item() = 텐서 값 하나를 숫자로
    return {"general_qa_acc": accuracy, "general_ppl": math.exp(loss)}


# ---------- LoRA 학습(SFT) ----------
def loss_history(log_history, key):
    """학습기의 기록에서 손실 값만 뽑아 (step, 손실) 쌍의 리스트로 만듦.

    입력
      log_history: 학습기가 남긴 기록(dict의 리스트)
      key: 뽑을 값의 이름("loss" = 학습 손실, "eval_loss" = 검증 손실)
    반환: [[step, 손실], …] (기록 순)
    """
    pairs = []
    for record in log_history:
        if key in record:
            pairs.append([record["step"], record[key]])
    return pairs


def train_sft(train_messages, val_messages, out_dir, four_bit=True, r=16, alpha=32, lr=0.0002,
              epochs=2, batch_size=8, max_steps=-1, mask_prompt=True):
    """대화 데이터로 LoRA 어댑터를 학습하고 저장.

    입력
      train_messages: 학습 대화 리스트(원소 = 메시지 리스트: system, user, assistant)
      val_messages: 검증 대화 리스트(같은 꼴)
      out_dir: 어댑터를 저장할 폴더(예: ax.output_path("adapter_sft"))
      four_bit: True면 QLoRA(4비트로 올린 모델 위에 학습), False면 bf16 모델 위에 학습
      r: LoRA 랭크
      alpha: LoRA 크기 조절 값
      lr: 학습률
      epochs: 학습 데이터를 도는 횟수
      batch_size: 배치 크기
      max_steps: step 수 한도(−1이면 epochs만큼 끝까지)
      mask_prompt: True면 답 칸만 손실에 넣음, False면 프롬프트 칸까지 손실에 넣음
    반환: 결과 dict
      four_bit, r, alpha, lr, mask_prompt: 받은 설정
      steps: 실제로 학습한 step 수
      trainable_params, total_params, trainable_pct: 학습되는 파라미터 수, 전체 수, 비율(%)
      elapsed_s: 학습에 걸린 시간(초)
      peak_vram_gb: 학습 중 텐서가 차지한 GPU 메모리 최대치(GiB)
      train_loss: [[step, 학습 손실], …] (5 step마다)
      eval_loss: [[step, 검증 손실], …] (10 step마다)
      adapter: 어댑터를 저장한 폴더
    - 끝나면 모델을 내리고 GPU 메모리를 돌려줌
    """
    tokenizer = load_tokenizer()
    tokenizer.padding_side = "right"              # 학습할 때는 오른쪽을 채움
    STATE["pad_token_id"] = tokenizer.pad_token_id
    train_samples = []
    for messages in train_messages:               # 대화마다 토큰화 + labels 마스킹
        sample = tokenize_with_mask(tokenizer, messages)
        if not mask_prompt:
            sample["labels"] = list(sample["input_ids"])   # 마스킹 없이 전부 학습 대상
        train_samples.append(sample)
    val_samples = []
    for messages in val_messages:
        sample = tokenize_with_mask(tokenizer, messages)
        if not mask_prompt:
            sample["labels"] = list(sample["input_ids"])
        val_samples.append(sample)
    reset_gpu_peak()
    model = load_model(BASE_MODEL, four_bit)
    if four_bit:
        # 4비트 모델을 학습할 수 있게 준비(중간 계산을 다시 해서 메모리를 아끼는 설정 포함)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()     # 중간 계산을 저장하지 않고 다시 계산(메모리 절약)
        model.enable_input_require_grads()        # 위 설정에서도 기울기가 어댑터까지 흐르게
    # LoRA 설정: 랭크, 크기 조절 값, 드롭아웃, 과제 종류(다음 토큰 예측), 붙일 층
    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                        target_modules=LORA_TARGETS)
    model = get_peft_model(model, config)         # 원래 가중치를 얼리고 LoRA 행렬을 붙임
    counts = count_parameters(model)
    # 학습 설정: 배치 크기, 학습률, epoch 수, cosine으로 줄어드는 학습률, 처음 5 step은 서서히 올림,
    #            5 step마다 손실 기록, 10 step마다 검증, 중간 저장 없음, 계산은 bf16
    arguments = TrainingArguments(
        output_dir=out_dir, per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size, gradient_accumulation_steps=1,
        learning_rate=lr, num_train_epochs=epochs, max_steps=max_steps,
        lr_scheduler_type="cosine", warmup_steps=5, logging_steps=5,
        eval_strategy="steps", eval_steps=10, save_strategy="no", bf16=True,
        report_to=[], remove_unused_columns=False, optim="adamw_torch", seed=42)
    start = time.time()
    trainer = Trainer(model=model, args=arguments, train_dataset=train_samples,
                      eval_dataset=val_samples, data_collator=pad_batch)
    trainer.train()
    elapsed = time.time() - start
    model.save_pretrained(out_dir)                # 어댑터만 저장(원래 가중치는 저장하지 않음)
    tokenizer.save_pretrained(out_dir)
    history = trainer.state.log_history
    result = {"four_bit": four_bit, "r": r, "alpha": alpha, "lr": lr,
              "steps": trainer.state.global_step,
              "trainable_params": counts["trainable"], "total_params": counts["total"],
              "trainable_pct": counts["trainable_pct"],
              "elapsed_s": round(elapsed, 1), "peak_vram_gb": gpu_peak_gib(),
              "train_loss": loss_history(history, "loss"),
              "eval_loss": loss_history(history, "eval_loss"),
              "adapter": out_dir, "mask_prompt": mask_prompt}
    trainer = None
    model = None
    free_gpu()
    return result


def measure_train_memory(name, four_bit, train_messages, steps=10, batch_size=8,
                         checkpointing=True, upcast=True):
    """모델 하나를 올려 LoRA 학습을 몇 step만 돌리고 GPU 메모리를 잼(어댑터는 저장하지 않음).

    입력
      name: HF 저장소 이름(학생 모델이 아닌 더 큰 모델도 됨)
      four_bit: True면 4비트로 올려 학습(QLoRA), False면 bf16으로 올려 학습(LoRA)
      train_messages: 학습 대화 리스트
      steps: 학습할 step 수
      batch_size: 배치 크기
      checkpointing: True면 중간 계산을 저장하지 않고 다시 계산(gradient checkpointing)
      upcast: 4비트일 때 True면 양자화하지 않은 층(임베딩, 정규화)을 32비트로 바꿔 학습
              (prepare_model_for_kbit_training의 기본 동작), False면 bf16 그대로
    반환: dict
      name, four_bit, steps, batch_size, checkpointing, upcast: 받은 설정
      load_gib: 모델을 올린 직후 텐서가 차지한 GPU 메모리(GiB, 가중치 몫)
      peak_gib: 학습 중 텐서가 차지한 GPU 메모리 최대치(GiB)
      elapsed_s: 학습에 걸린 시간(초)
      trainable_params, total_params: 학습되는 파라미터 수, 전체 수
    - 끝나면 모델을 내리고 GPU 메모리를 돌려줌
    """
    tokenizer = load_tokenizer(name)
    tokenizer.padding_side = "right"
    STATE["pad_token_id"] = tokenizer.pad_token_id
    samples = []
    for messages in train_messages:
        samples.append(tokenize_with_mask(tokenizer, messages))
    free_gpu()
    reset_gpu_peak()
    model = load_model(name, four_bit)
    load_gib = gpu_peak_gib()
    if four_bit and upcast:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=checkpointing)
    elif checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                        target_modules=LORA_TARGETS)
    model = get_peft_model(model, config)
    counts = count_parameters(model)
    arguments = TrainingArguments(
        output_dir=ax.output_path("memory_probe"), per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=1, learning_rate=0.0002, max_steps=steps,
        warmup_steps=0, logging_steps=steps, save_strategy="no", bf16=True, report_to=[],
        remove_unused_columns=False, optim="adamw_torch", seed=42)
    start = time.time()
    trainer = Trainer(model=model, args=arguments, train_dataset=samples, data_collator=pad_batch)
    trainer.train()
    elapsed = time.time() - start
    result = {"name": name, "four_bit": four_bit, "steps": steps, "batch_size": batch_size,
              "checkpointing": checkpointing, "upcast": upcast, "load_gib": load_gib,
              "peak_gib": gpu_peak_gib(), "elapsed_s": round(elapsed, 1),
              "trainable_params": counts["trainable"], "total_params": counts["total"]}
    trainer = None
    model = None
    free_gpu()
    return result


# ---------- GRPO 학습 ----------
def call_reward(index, completions, columns):
    """보상 함수 하나를 답마다 불러 점수 리스트를 만듦(grpo_reward_… 함수가 부름).

    입력
      index: STATE["rewards"]에서 부를 보상 함수의 번호
      completions: 학습기가 넘겨준 답 리스트(답 하나 = [{"role": "assistant", "content": 글}])
      columns: 학습기가 넘겨준 데이터 열 dict(열 이름 → 답마다의 값 리스트)
    반환: 점수 리스트(답과 같은 순서)
    - 실습에서 쓰는 보상 함수의 꼴: reward(text, row) → 점수
        text: 답 글, row: 그 답의 티켓 dict(ticket, category, priority)
    """
    function = STATE["rewards"][index]
    scores = []
    for position in range(len(completions)):
        completion = completions[position]
        text = completion
        if isinstance(completion, list):         # 메시지 리스트로 온 답이면 글만 꺼냄
            text = completion[0]["content"]
        row = {}
        for name in STATE["columns"]:            # 이 답에 해당하는 티켓의 값들
            row[name] = columns[name][position]
        scores.append(float(function(text, row)))
    return scores


def grpo_reward_1(completions, **columns):
    """첫 번째 보상 함수를 학습기가 부르는 꼴로 감쌈.

    입력
      completions: 답 리스트
      **columns: 학습기가 데이터의 열을 '이름=값 리스트' 꼴로 넘겨주는 것을 dict 하나로 받음
    반환: 점수 리스트
    """
    return call_reward(0, completions, columns)


def grpo_reward_2(completions, **columns):
    """두 번째 보상 함수를 학습기가 부르는 꼴로 감쌈.

    입력
      completions: 답 리스트
      **columns: 데이터의 열(이름 → 값 리스트)
    반환: 점수 리스트
    """
    return call_reward(1, completions, columns)


def grpo_reward_3(completions, **columns):
    """세 번째 보상 함수를 학습기가 부르는 꼴로 감쌈.

    입력
      completions: 답 리스트
      **columns: 데이터의 열(이름 → 값 리스트)
    반환: 점수 리스트
    """
    return call_reward(2, completions, columns)


def grpo_log(log_history, names):
    """GRPO 학습기의 기록을 실습에서 읽기 쉬운 행 리스트로 줄임.

    입력
      log_history: 학습기가 남긴 기록(dict의 리스트)
      names: 보상 함수 이름 리스트(넘긴 순서)
    반환: 행 dict의 리스트(기록 하나가 한 행)
      step: step 번호
      reward: 그 구간의 평균 보상(모든 보상 함수의 합)
      reward_std: 같은 티켓에서 뽑은 답들 사이의 보상 표준편차 평균(0이면 답들의 점수가 모두 같음)
      kl: 학습 전 모델과의 KL
      completion_length: 답의 평균 토큰 수
      (보상 함수 이름): 그 보상 함수만의 평균 점수
    """
    wrappers = ["grpo_reward_1", "grpo_reward_2", "grpo_reward_3"]
    rows = []
    for record in log_history:
        if "reward" not in record:
            continue
        row = {"step": record["step"], "reward": record["reward"],
               "reward_std": record.get("reward_std"), "kl": record.get("kl"),
               "completion_length": record.get("completions/mean_length")}
        for index in range(len(names)):
            row[names[index]] = record.get("rewards/" + wrappers[index] + "/mean")
        rows.append(row)
    return rows


def train_grpo(rows, rewards, out_dir, start_adapter="", steps=60, num_generations=8,
               lr=0.00005, beta=0.04, max_completion_length=32, temperature=1.0):
    """보상 함수로 GRPO 학습을 하고 어댑터를 저장.

    입력
      rows: 티켓 dict의 리스트(ticket, category, priority) — step마다 한 건씩 씀
      rewards: 보상 함수 리스트(1~3개, 괄호 없이 넘김), 각 함수는 reward(text, row) → 점수
               보상 = 함수들의 점수 합
      out_dir: 어댑터를 저장할 폴더(예: ax.output_path("adapter_grpo"))
      start_adapter: 이어서 학습할 어댑터 폴더(""이면 원래 모델에 새 LoRA를 붙여 시작)
      steps: 학습할 step 수
      num_generations: 티켓 하나에 뽑는 답의 수
      lr: 학습률
      beta: KL 항의 무게(0이면 KL을 계산하지 않음)
      max_completion_length: 답 하나의 최대 토큰 수
      temperature: 답을 뽑을 때의 temperature(클수록 답이 다양해짐)
    반환: 결과 dict
      steps, num_generations, lr, beta, max_completion_length, temperature: 받은 설정
      start_adapter: 시작한 어댑터 폴더("" = 원래 모델)
      reward_names: 보상 함수 이름 리스트
      log: 기록 행 리스트(grpo_log, 2 step마다)
      elapsed_s: 학습에 걸린 시간(초)
      peak_vram_gb: 학습 중 텐서가 차지한 GPU 메모리 최대치(GiB)
      adapter: 어댑터를 저장한 폴더
    - 한 step = 티켓 1건에 답 num_generations개를 뽑아 채점하고 가중치를 한 번 고침
    - 끝나면 모델을 내리고 GPU 메모리를 돌려줌
    """
    if len(rewards) < 1 or len(rewards) > 3:
        raise ValueError("보상 함수는 1~3개")
    names = []
    for function in rewards:
        names.append(function.__name__)          # __name__ = 함수 이름 글
    STATE["rewards"] = rewards
    STATE["columns"] = ["ticket", "category", "priority"]
    wrappers = [grpo_reward_1, grpo_reward_2, grpo_reward_3][:len(rewards)]
    records = []
    for row in rows:                             # 학습기가 읽는 꼴: prompt(메시지) + 채점에 쓸 열
        records.append({"prompt": tickets.to_messages(row), "ticket": row["ticket"],
                        "category": row["category"], "priority": row["priority"]})
    dataset = Dataset.from_list(records)
    tokenizer = load_tokenizer()
    # GRPO 설정: 답 수, 답 길이, KL 무게, 학습률, 배치 크기(= 답 수 → step마다 티켓 1건),
    #            step 수, 2 step마다 기록, 중간 저장 없음, 계산은 bf16, 생각 출력 끔
    arguments = GRPOConfig(
        output_dir=out_dir, num_generations=num_generations,
        max_completion_length=max_completion_length, beta=beta, learning_rate=lr,
        per_device_train_batch_size=num_generations, gradient_accumulation_steps=1,
        max_steps=steps, logging_steps=2, save_strategy="no", bf16=True, report_to=[],
        temperature=temperature, use_vllm=False, seed=42,
        chat_template_kwargs={"enable_thinking": False})
    reset_gpu_peak()
    if start_adapter != "":
        model = load_model(BASE_MODEL, False, start_adapter, True)   # 어댑터를 이어서 학습
        config = None
    else:
        model = load_model(BASE_MODEL, False)
        config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                            target_modules=LORA_TARGETS)
    start = time.time()
    trainer = GRPOTrainer(model=model, reward_funcs=wrappers, args=arguments,
                          train_dataset=dataset, processing_class=tokenizer, peft_config=config)
    trainer.train()
    elapsed = time.time() - start
    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    result = {"steps": steps, "num_generations": num_generations, "lr": lr, "beta": beta,
              "max_completion_length": max_completion_length, "temperature": temperature,
              "start_adapter": start_adapter, "reward_names": names,
              "log": grpo_log(trainer.state.log_history, names),
              "elapsed_s": round(elapsed, 1), "peak_vram_gb": gpu_peak_gib(), "adapter": out_dir}
    trainer = None
    model = None
    free_gpu()
    return result


def train_grpo_seed(rows, rewards, out_dir, start_adapter="", steps=60, num_generations=8,
                    lr=0.00005, beta=0.04, max_completion_length=32, temperature=1.0,
                    seed=42, tickets_per_step=1):
    """train_grpo와 같고, 시드와 step마다 쓰는 티켓 수를 고를 수 있음.

    입력: train_grpo와 같음, 더하여
      seed: 학습기의 난수 출발값(티켓 순서, 답 뽑기, LoRA 초깃값)
      tickets_per_step: step마다 쓰는 티켓 수(배치 = 티켓 수 × num_generations)
    반환: train_grpo와 같은 결과 dict + seed, tickets_per_step
    - 티켓을 여럿 쓰면 step마다 여러 그룹의 어드밴티지를 평균해 고치므로 한 티켓에 휘둘리는 정도가 줄어듦
    """
    if len(rewards) < 1 or len(rewards) > 3:
        raise ValueError("보상 함수는 1~3개")
    names = []
    for function in rewards:
        names.append(function.__name__)
    STATE["rewards"] = rewards
    STATE["columns"] = ["ticket", "category", "priority"]
    wrappers = [grpo_reward_1, grpo_reward_2, grpo_reward_3][:len(rewards)]
    records = []
    for row in rows:
        records.append({"prompt": tickets.to_messages(row), "ticket": row["ticket"],
                        "category": row["category"], "priority": row["priority"]})
    dataset = Dataset.from_list(records)
    tokenizer = load_tokenizer()
    arguments = GRPOConfig(
        output_dir=out_dir, num_generations=num_generations,
        max_completion_length=max_completion_length, beta=beta, learning_rate=lr,
        per_device_train_batch_size=num_generations * tickets_per_step,
        gradient_accumulation_steps=1, max_steps=steps, logging_steps=2, save_strategy="no",
        bf16=True, report_to=[], temperature=temperature, use_vllm=False, seed=seed,
        data_seed=seed, chat_template_kwargs={"enable_thinking": False})
    reset_gpu_peak()
    if start_adapter != "":
        model = load_model(BASE_MODEL, False, start_adapter, True)
        config = None
    else:
        model = load_model(BASE_MODEL, False)
        config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                            target_modules=LORA_TARGETS)
    start = time.time()
    trainer = GRPOTrainer(model=model, reward_funcs=wrappers, args=arguments,
                          train_dataset=dataset, processing_class=tokenizer, peft_config=config)
    trainer.train()
    elapsed = time.time() - start
    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    result = {"steps": steps, "num_generations": num_generations, "lr": lr, "beta": beta,
              "max_completion_length": max_completion_length, "temperature": temperature,
              "start_adapter": start_adapter, "reward_names": names, "seed": seed,
              "tickets_per_step": tickets_per_step,
              "log": grpo_log(trainer.state.log_history, names),
              "elapsed_s": round(elapsed, 1), "peak_vram_gb": gpu_peak_gib(), "adapter": out_dir}
    trainer = None
    model = None
    free_gpu()
    return result


# ---------- 어댑터 합치기 ----------
def merge_adapter(adapter_dir, out_dir):
    """어댑터를 원래 모델의 가중치에 합쳐 모델 하나로 저장.

    입력
      adapter_dir: 어댑터 폴더
      out_dir: 합친 모델을 저장할 폴더(예: ax.output_path("merged_sft"))
    반환: dict {"path": 저장한 폴더, "seconds": 걸린 시간(초)}
    - 합치는 식: W ← W + (alpha ÷ r) × B × A, 그 뒤 LoRA 행렬은 떼어 냄
    - bf16으로 올린 원래 모델에 합침(4비트로 올린 모델에는 합치지 않음)
    - 끝나면 모델을 내리고 GPU 메모리를 돌려줌
    """
    start = time.time()
    model = load_model(BASE_MODEL, False, adapter_dir)
    merged = model.merge_and_unload()             # 합친 뒤 LoRA 층을 떼어 낸 모델
    merged.save_pretrained(out_dir)
    tokenizer = load_tokenizer()
    tokenizer.save_pretrained(out_dir)
    model = None
    merged = None
    free_gpu()
    return {"path": out_dir, "seconds": round(time.time() - start, 1)}


# ---------- 자가 점검 ----------
def self_check():
    """토크나이저만 올려 프롬프트, 마스킹, 배치 채우기를 확인하고 값을 화면에 냄(GPU 불필요).

    입력: 없음
    반환: 없음
    """
    tokenizer = load_tokenizer()
    row = tickets.load_split("train")[0]
    messages = row["messages"]
    prompt = chat_prompt(tokenizer, messages[:-1])
    full = chat_text(tokenizer, messages)
    sample = tokenize_with_mask(tokenizer, messages)
    target_ids = []
    for index in range(len(sample["input_ids"])):
        if sample["labels"][index] != IGNORE:    # IGNORE가 아닌 칸 = 학습 대상
            target_ids.append(sample["input_ids"][index])
    target = decode(tokenizer, target_ids)
    STATE["pad_token_id"] = tokenizer.pad_token_id
    short = tokenize_with_mask(tokenizer, messages, 40)
    batch = pad_batch([sample, short])
    print("프롬프트 끝:", repr(prompt[-40:]))
    print("전체 토큰 수:", len(sample["input_ids"]), "학습 대상 토큰 수:", len(target_ids))
    print("학습 대상 복원:", repr(target))
    print("배치 모양:", list(batch["input_ids"].shape))
    assert full.startswith(prompt), "대화 전체 글이 프롬프트 글로 시작하지 않음"
    assert target.strip().startswith("{"), "학습 대상이 정답 JSON으로 시작하지 않음"
    assert "category" in target, "학습 대상에 정답이 없음"
    assert len(sample["labels"]) == len(sample["input_ids"]), "labels 길이가 다름"
    assert list(batch["input_ids"].shape) == [2, len(sample["input_ids"])], "배치 모양이 다름"
    assert batch["labels"][1][-1].item() == IGNORE, "채운 칸의 labels가 IGNORE가 아님"
    print("[PASS] train_common")


# 이 파일을 직접 실행했을 때만 자가 점검을 함 (다른 파일에서 import하면 실행하지 않음)
if __name__ == "__main__":
    self_check()
