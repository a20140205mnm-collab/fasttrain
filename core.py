"""핵심 로직: 데이터 프로파일링 -> 후보 설정 실측 -> 가장 빠른 설정으로 본 학습.

원칙: 추측하지 않고 '실제 tokens/s'를 재서 고른다.
"""
try:  # unsloth는 transformers/trl보다 먼저
    from unsloth import FastLanguageModel
    HAS_UNSLOTH = True
except Exception:
    FastLanguageModel = None
    HAS_UNSLOTH = False

import gc
import inspect
import json
import os
import time
from dataclasses import dataclass, asdict

import torch
from datasets import Dataset
from transformers import AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]


@dataclass
class Cfg:
    model: str
    data: str                         # messages 형식 JSONL
    out: str = "outputs/fasttrain"
    max_seq_cap: int = 2048           # 데이터 길이 분포로 자동 축소됨(상한)
    epochs: float = 1.0
    lr: float = 2e-4
    effective_batch: int = 16         # batch*accum 고정 -> 후보 간 공정 비교
    lora_r: int = 16
    lora_alpha: int = 16
    load_4bit: bool = True
    pack: bool = True                 # 시퀀스 패킹
    autotune: bool = True             # 후보 설정 실측 후 최적 선택
    tune_steps: int = 5
    seed: int = 3407
    merge: bool = False


# ------------------------------------------------------------------ 환경
def hw():
    if not torch.cuda.is_available():
        return {"gpu": "cpu", "cc": 0, "vram": 0.0}
    p = torch.cuda.get_device_properties(0)
    return {"gpu": p.name, "cc": p.major, "vram": round(p.total_memory / 2**30, 1)}


def use_bf16(h):
    # T4(cc 7.5)는 bf16 네이티브 미지원. is_bf16_supported()는 에뮬레이션으로
    # True가 나올 수 있어 compute capability로 직접 판단한다.
    return h["cc"] >= 8


# ------------------------------------------------------------------ 데이터
def load_texts(cfg):
    tok = AutoTokenizer.from_pretrained(cfg.model)
    rows = []
    with open(cfg.data, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                m = json.loads(line).get("messages")
                if m:
                    rows.append({"messages": m})
    if not rows:
        raise SystemExit("데이터에서 messages를 찾지 못했습니다.")
    ds = Dataset.from_list(rows)
    ds = ds.map(
        lambda b: {"text": [tok.apply_chat_template(m, tokenize=False) for m in b["messages"]]},
        batched=True, remove_columns=["messages"], desc="chat template")
    return ds, tok


def profile_data(ds, tok, cap):
    """토큰 길이 분포를 보고 max_seq를 정한다. 길이를 줄이는 게 가장 확실한 속도 이득."""
    ids = tok(ds["text"], add_special_tokens=False)["input_ids"]
    lens = sorted(len(x) for x in ids)
    n = len(lens)

    def q(p):
        return lens[min(n - 1, int(p * n))]

    seq = min(cap, max(128, ((q(0.98) + 63) // 64) * 64))
    return {
        "n": n, "mean": sum(lens) / n, "p50": q(0.5), "p95": q(0.95),
        "p98": q(0.98), "max": lens[-1], "seq": seq,
        "truncated": sum(1 for x in lens if x > seq) / n,
    }


# ------------------------------------------------------------------ 모델
def load_model(cfg, seq, ckpt, h):
    if HAS_UNSLOTH:
        model, tok = FastLanguageModel.from_pretrained(
            model_name=cfg.model, max_seq_length=seq,
            dtype=None, load_in_4bit=cfg.load_4bit)
        model = FastLanguageModel.get_peft_model(
            model, r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0,
            bias="none", target_modules=LORA_TARGETS,
            use_gradient_checkpointing=ckpt, random_state=cfg.seed)
        return model, tok

    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    dtype = torch.bfloat16 if use_bf16(h) else torch.float16
    quant = None
    if cfg.load_4bit:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=dtype)
    attn = "flash_attention_2" if h["cc"] >= 8 else "sdpa"  # T4는 FA2 불가
    try:
        tok = AutoTokenizer.from_pretrained(cfg.model)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model, torch_dtype=dtype, quantization_config=quant,
            attn_implementation=attn, device_map="auto")
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model, torch_dtype=dtype, quantization_config=quant, device_map="auto")
    if quant is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=bool(ckpt))
    elif ckpt:
        model.gradient_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.0, bias="none",
        target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    return model, tok


# ------------------------------------------------------------------ 트레이너
class Meter(TrainerCallback):
    def __init__(self, tokens_per_step, skip=1, verbose=False):
        self.tps, self.skip, self.verbose = tokens_per_step, skip, verbose
        self.t = []

    def on_step_end(self, args, state, control, **kw):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t.append(time.time())

    def on_log(self, args, state, control, logs=None, **kw):
        if self.verbose:
            r = self.result()
            if r:
                print(f"[speed] {r['its']:.3f} it/s | {r['tok_s']:,.0f} tok/s")

    def result(self):
        n = len(self.t) - 1 - self.skip
        if n < 1:
            return None
        dt = self.t[-1] - self.t[self.skip]
        return {"its": n / dt, "tok_s": n * self.tps / dt}


def make_trainer(cfg, model, tok, ds, h, seq, batch, max_steps=-1):
    accum = max(1, cfg.effective_batch // batch)
    bf16 = use_bf16(h)
    kw = dict(
        output_dir=cfg.out, per_device_train_batch_size=batch,
        gradient_accumulation_steps=accum, num_train_epochs=cfg.epochs,
        max_steps=max_steps, learning_rate=cfg.lr, lr_scheduler_type="cosine",
        warmup_ratio=0.03, weight_decay=0.01, bf16=bf16, fp16=not bf16,
        optim="adamw_8bit", logging_steps=5,
        save_strategy="no" if max_steps > 0 else "epoch", report_to="none",
        seed=cfg.seed, dataset_text_field="text", max_seq_length=seq,
        packing=cfg.pack, group_by_length=not cfg.pack,
        dataloader_num_workers=2, dataloader_pin_memory=True,
        dataset_num_proc=min(4, os.cpu_count() or 1),
    )
    valid = set(inspect.signature(SFTConfig.__init__).parameters)
    if "max_seq_length" not in valid and "max_length" in valid:
        kw["max_length"] = kw.pop("max_seq_length")
    kw = {k: v for k, v in kw.items() if k in valid}

    tk = dict(model=model, train_dataset=ds, args=SFTConfig(**kw))
    if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters:
        tk["processing_class"] = tok
    else:
        tk["tokenizer"] = tok
    return SFTTrainer(**tk)


def tokens_per_step(cfg, prof, seq):
    # 패킹이면 거의 전부 실제 토큰, 아니면 평균 길이(패딩은 낭비로 침)
    per = seq if cfg.pack else min(prof["mean"], seq)
    return cfg.effective_batch * per


def _is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


# ------------------------------------------------------------------ 튜닝
def _candidates(cfg):
    # (gradient checkpointing, micro-batch). 체크포인팅을 끄면 재계산이 없어 빠르지만 VRAM을 더 씀.
    order = [(False, 1), (False, 2), (False, 4), ("unsloth", 2), ("unsloth", 4), ("unsloth", 8)]
    return [(c, b) for c, b in order if cfg.effective_batch % b == 0]


def tune(cfg, ds, prof, h):
    seq = prof["seq"]
    tps = tokens_per_step(cfg, prof, seq)
    blocked, results = set(), []
    for ckpt, b in _candidates(cfg):
        if ckpt in blocked:
            continue
        model = trainer = None
        res = None
        try:
            model, tok = load_model(cfg, seq, ckpt, h)
            trainer = make_trainer(cfg, model, tok, ds, h, seq, b, max_steps=cfg.tune_steps)
            meter = Meter(tps, skip=2)
            trainer.add_callback(meter)
            trainer.train()
            res = meter.result()
        except Exception as e:  # noqa: BLE001
            if _is_oom(e):
                blocked.add(ckpt)
                res = "oom"
            else:
                raise
        finally:
            del trainer, model
            gc.collect()
            torch.cuda.empty_cache()
        print(f"[tune] ckpt={ckpt!s:8} batch={b}: " +
              ("OOM" if res == "oom" else f"{res['its']:.3f} it/s, {res['tok_s']:,.0f} tok/s"))
        if isinstance(res, dict):
            results.append({"ckpt": ckpt, "batch": b, **res})
    if not results:
        raise SystemExit("모든 후보가 OOM/실패. max_seq_cap이나 모델 크기를 줄여 보세요.")
    return max(results, key=lambda r: r["tok_s"])


# ------------------------------------------------------------------ 진입점
def train(model=None, data=None, cfg=None, **kw):
    cfg = cfg or Cfg(model=model, data=data, **kw)
    h = hw()
    print(f"[fasttrain] GPU={h['gpu']} cc={h['cc']} VRAM={h['vram']}GB "
          f"unsloth={'ON' if HAS_UNSLOTH else 'OFF'} dtype={'bf16' if use_bf16(h) else 'fp16'}")
    ds, tok0 = load_texts(cfg)
    prof = profile_data(ds, tok0, cfg.max_seq_cap)
    print(f"[fasttrain] 길이 평균 {prof['mean']:.0f} / p95 {prof['p95']} / max {prof['max']} "
          f"-> max_seq={prof['seq']} (잘림 {prof['truncated']:.1%})")

    if cfg.autotune and torch.cuda.is_available():
        best = tune(cfg, ds, prof, h)
    else:
        best = {"ckpt": "unsloth", "batch": 4}
    print(f"[fasttrain] 선택: {best}")

    model, tok = load_model(cfg, prof["seq"], best["ckpt"], h)
    trainer = make_trainer(cfg, model, tok, ds, h, prof["seq"], best["batch"])
    trainer.add_callback(Meter(tokens_per_step(cfg, prof, prof["seq"]), skip=2, verbose=True))
    trainer.train()

    os.makedirs(cfg.out, exist_ok=True)
    model.save_pretrained(cfg.out)
    tok.save_pretrained(cfg.out)
    with open(os.path.join(cfg.out, "fasttrain_choice.json"), "w") as f:
        json.dump({"cfg": asdict(cfg), "profile": prof, "choice": best}, f, ensure_ascii=False, indent=2)
    if cfg.merge and HAS_UNSLOTH:
        model.save_pretrained_merged(cfg.out + "-merged", tok, save_method="merged_16bit")
    return trainer
