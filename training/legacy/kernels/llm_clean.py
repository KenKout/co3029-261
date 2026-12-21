"""GPU Wave 2 (Kaggle T4 x2): Cross-Architecture Next-Token Logit ('1'..'5') QLoRA on Clean Split-SubVenue Title.

4 genuinely diverse foundation LLM architectures:
  GPU 0: unsloth/gemma-2-9b-it (Gemma-2 9B) + Qwen/Qwen3-8B (Clean Split-SubVenue Pure-Title, NO gloss!)
  GPU 1: unsloth/Meta-Llama-3.1-8B-Instruct (Llama-3.1 8B) + mistralai/Mistral-Nemo-Instruct-2407 (Mistral 12B)

Strictly leak-free Handoff 6 stages (dev0..3 without confirmation, confirmation, full with 2-seed refit).
Safe manual BCE outside autocast; noise-robust label smoothing (0.06) + Ordinal CDF BCE + Binary P(y>1) BCE.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("/kaggle/working")


def find_data_dir() -> Path:
    matches = glob.glob("/kaggle/input/**/train_boost.csv", recursive=True)
    if not matches:
        raise FileNotFoundError("Could not find train_boost.csv under /kaggle/input")
    return Path(matches[0]).parent


GPU0_JOBS = [
    {
        "tag": "gemma2_9b_clean_logit",
        "model": "unsloth/gemma-2-9b-it",
        "fallback_model": "Qwen/Qwen2.5-7B-Instruct",
        "lr": 1.0e-4, "epochs": 3, "bs": 8, "grad_accum": 2, "lora_r": 16, "lora_alpha": 32,
        "max_len": 96, "seed": 42, "full_seeds": [42, 142], "eager_attn": True,
    },
]

GPU1_JOBS = [
    {
        "tag": "llama31_8b_clean_logit",
        "model": "unsloth/Meta-Llama-3.1-8B-Instruct",
        "fallback_model": "NousResearch/Hermes-3-Llama-3.1-8B",
        "lr": 1.0e-4, "epochs": 3, "bs": 8, "grad_accum": 2, "lora_r": 16, "lora_alpha": 32,
        "max_len": 96, "seed": 101, "full_seeds": [101, 201], "eager_attn": False,
    },
]


def format_clean_prompt(row) -> str:
    authors = str(row.authors)[:120] if str(row.authors) else "Unknown"
    sv_label = str(getattr(row, "sub_venue_label", "") or str(row.venue).upper())
    return (
        "Rate this computer science researcher's reading priority from 1 (skip) to 5 (must read).\n"
        f"Venue: {sv_label} ({row.year})\n"
        f"Title: {row.title}\n"
        f"Authors: {authors}\n"
        "Rating (1-5): "
    )


def run_worker(jobs: list[dict], worker_name: str):
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    data_dir = find_data_dir()
    train = pd.read_csv(data_dir / "train_boost.csv", keep_default_na=False)
    test = pd.read_csv(data_dir / "test_boost.csv", keep_default_na=False)
    train["Label"] = train["Label"].astype(int)
    dev_str = "cuda"

    def get_digit_ids(tok) -> list[int]:
        ids = []
        for d in ("1", "2", "3", "4", "5"):
            enc = tok.encode(d, add_special_tokens=False)
            tid = enc[-1]
            assert tok.decode([tid]).strip() == d, f"Digit {d} decoded as {tok.decode([tid])!r} (enc={enc})"
            ids.append(tid)
        return ids

    def build_model(cfg: dict):
        for candidate in (cfg["model"], cfg["fallback_model"]):
            try:
                tok = AutoTokenizer.from_pretrained(candidate, trust_remote_code=True)
                tok.padding_side = "right"
                if tok.pad_token is None:
                    tok.pad_token = tok.eos_token
                digit_ids = get_digit_ids(tok)
                qcfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                extra_kw = {"attn_implementation": "eager"} if (cfg.get("eager_attn") or "gemma" in candidate.lower()) else {}
                model = AutoModelForCausalLM.from_pretrained(
                    candidate,
                    quantization_config=qcfg,
                    device_map={"": 0},
                    trust_remote_code=True,
                    **extra_kw,
                )
                model = prepare_model_for_kbit_training(
                    model,
                    use_gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant": False},
                )
                model.config.use_cache = False
                model.config.pad_token_id = tok.pad_token_id
                lora_cfg = LoraConfig(
                    r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.05,
                    bias="none", task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                )
                model = get_peft_model(model, lora_cfg)
                for p in model.parameters():
                    if p.requires_grad:
                        p.data = p.data.float()
                return model, tok, digit_ids, candidate
            except Exception as e:
                print(f"[{worker_name}] Could not load {candidate}: {repr(e)[:300]}", flush=True)
        raise RuntimeError(f"All candidates failed for {cfg['tag']}")

    def make_loader(tok, texts, labels=None, bs=8, max_len=120, shuffle=False):
        ix = np.arange(len(texts))

        def collate(batch_ix):
            enc = tok([texts[i] for i in batch_ix], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            if labels is not None:
                enc["y"] = torch.tensor([labels[i] for i in batch_ix], dtype=torch.long)
            return enc

        return DataLoader(ix, batch_size=bs, shuffle=shuffle, collate_fn=collate)

    def extract_5_logits(model, input_ids, attention_mask, digit_ids_t):
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        last_pos = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        return out.logits[batch_idx, last_pos][:, digit_ids_t].float()

    def ordinal_hybrid_loss(logits_5: torch.Tensor, y_int: torch.Tensor) -> torch.Tensor:
        loss_ce = F.cross_entropy(logits_5, y_int - 1, label_smoothing=0.06)
        probs = F.softmax(logits_5, dim=-1)
        c_pred = torch.flip(torch.cumsum(torch.flip(probs[:, 1:], dims=[1]), dim=1), dims=[1]).clamp(1e-6, 1.0 - 1e-6)
        thresholds = torch.tensor([1, 2, 3, 4], device=logits_5.device).unsqueeze(0)
        c_true = (y_int.unsqueeze(1) > thresholds).float()
        loss_ord = -(c_true * torch.log(c_pred) + (1.0 - c_true) * torch.log(1.0 - c_pred)).mean()
        p_good = (1.0 - probs[:, 0]).clamp(1e-6, 1.0 - 1e-6)
        y_bin = (y_int > 1).float()
        loss_bin = -(y_bin * torch.log(p_good) + (1.0 - y_bin) * torch.log(1.0 - p_good)).mean()
        return 0.5 * loss_ce + 1.0 * loss_ord + 1.0 * loss_bin

    @torch.no_grad()
    def predict_probs(model, tok, digit_ids_t, texts, max_len=120, bs=16) -> np.ndarray:
        model.eval()
        out = []
        for batch in make_loader(tok, texts, bs=bs, max_len=max_len, shuffle=False):
            with torch.autocast("cuda", dtype=torch.float16):
                logits_5 = extract_5_logits(model, batch["input_ids"].to(dev_str), batch["attention_mask"].to(dev_str), digit_ids_t)
            out.append(F.softmax(logits_5.float(), dim=-1).cpu().numpy())
        return np.vstack(out)

    def fit_and_predict(cfg, tr_texts, tr_y, pred_text_lists, seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model, tok, digit_ids, actual = build_model(cfg)
        digit_ids_t = torch.tensor(digit_ids, dtype=torch.long, device=dev_str)
        dl = make_loader(tok, tr_texts, tr_y, bs=cfg["bs"], max_len=cfg["max_len"], shuffle=True)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01)
        ga = cfg["grad_accum"]
        steps = max(1, (len(dl) + ga - 1) // ga) * cfg["epochs"]
        sch = get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)
        scaler = torch.amp.GradScaler("cuda")

        for ep in range(cfg["epochs"]):
            model.train()
            opt.zero_grad()
            for step, batch in enumerate(dl):
                input_ids = batch["input_ids"].to(dev_str)
                attention_mask = batch["attention_mask"].to(dev_str)
                yy = batch["y"].to(dev_str)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits_5 = extract_5_logits(model, input_ids, attention_mask, digit_ids_t)
                loss = ordinal_hybrid_loss(logits_5.float(), yy) / ga
                scaler.scale(loss).backward()
                if (step + 1) % ga == 0 or (step + 1) == len(dl):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
                    sch.step()
        preds = [predict_probs(model, tok, digit_ids_t, texts, max_len=cfg["max_len"]) for texts in pred_text_lists]
        del model, opt, sch, scaler
        torch.cuda.empty_cache()
        return preds, actual

    log = []
    non_iclp = (train["venue"].values != "iclp")
    st_arr = train["handoff_stage"].values
    tr_prompts = [format_clean_prompt(r) for r in train.itertuples()]
    te_prompts = [format_clean_prompt(r) for r in test.itertuples()]
    y_all = train["Label"].values
    w_gain = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    for cfg in jobs:
        t0 = time.time()
        tag = cfg["tag"]
        oof_p = np.full((len(train), 5), np.nan, dtype=np.float64)
        te_bag = np.zeros((len(test), 5), dtype=np.float64)
        te_full = np.zeros((len(test), 5), dtype=np.float64)
        actual = cfg["model"]
        try:
            for s_idx, stage in enumerate(("dev0", "dev1", "dev2", "dev3", "confirmation")):
                ts = time.time()
                tr_m = ((st_arr != "confirmation") if stage == "confirmation" else ((st_arr != stage) & (st_arr != "confirmation"))) & non_iclp
                va_m = (st_arr == stage) & non_iclp
                tr_idx, va_idx = np.flatnonzero(tr_m), np.flatnonzero(va_m)
                assert not (set(train["group"].values[tr_idx]) & set(train["group"].values[va_idx]))
                (vp, tp), actual = fit_and_predict(cfg, [tr_prompts[i] for i in tr_idx], y_all[tr_idx], [[tr_prompts[i] for i in va_idx], te_prompts], seed=cfg["seed"] + s_idx)
                oof_p[va_idx] = vp
                te_bag += tp / 5.0
                auc = roc_auc_score((y_all[va_idx] > 1).astype(int), 1.0 - vp[:, 0])
                rho = spearmanr(vp @ w_gain, y_all[va_idx]).statistic
                print(f"[{worker_name}] {tag} {stage}: AUC={auc:.4f} rho={rho:.4f} ({time.time() - ts:.0f}s)", flush=True)

            full_idx = np.flatnonzero(non_iclp)
            for sd in cfg["full_seeds"]:
                ts = time.time()
                (tp,), actual = fit_and_predict(cfg, [tr_prompts[i] for i in full_idx], y_all[full_idx], [te_prompts], seed=sd)
                te_full += tp / len(cfg["full_seeds"])
                print(f"[{worker_name}] {tag} full(seed={sd}): done ({time.time() - ts:.0f}s)", flush=True)

            valid_ix = np.flatnonzero(non_iclp)
            pv = oof_p[valid_ix]
            oof_df = pd.DataFrame({
                "id": train["id"].values[valid_ix], "stage": train["handoff_stage"].values[valid_ix],
                "pred_gain": pv @ w_gain, "pred_pgood": 1.0 - pv[:, 0],
                "p1": pv[:, 0], "p2": pv[:, 1], "p3": pv[:, 2], "p4": pv[:, 3], "p5": pv[:, 4],
            })
            oof_df.to_csv(OUT / f"oof_{tag}.csv", index=False)
            te_df = pd.DataFrame({
                "id": test["id"].values,
                "pred_gain_full": te_full @ w_gain, "pred_pgood_full": 1.0 - te_full[:, 0],
                "pred_gain_bag": te_bag @ w_gain, "pred_pgood_bag": 1.0 - te_bag[:, 0],
                "p1": te_full[:, 0], "p2": te_full[:, 1], "p3": te_full[:, 2], "p4": te_full[:, 3], "p5": te_full[:, 4],
            })
            te_df.to_csv(OUT / f"test_{tag}.csv", index=False)

            dev_m = oof_df["stage"].values != "confirmation"
            y_dev = y_all[valid_ix][dev_m]
            entry = {
                "tag": tag, "actual_model": actual,
                "dev_auc": float(roc_auc_score((y_dev > 1).astype(int), oof_df["pred_pgood"].values[dev_m])),
                "dev_spearman": float(spearmanr(oof_df["pred_gain"].values[dev_m], y_dev).statistic),
                "seconds": float(time.time() - t0),
            }
            log.append(entry)
            print(f"[{worker_name}] SAVED {tag}: {entry}", flush=True)
            (OUT / f"log_{worker_name}.json").write_text(json.dumps(log, indent=2))
        except Exception as e:
            import traceback
            print(f"[{worker_name}] FAILED {tag}: {e}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        w = sys.argv[1]
        run_worker({"gpu0": GPU0_JOBS, "gpu1": GPU1_JOBS}[w], w)
    else:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft", "bitsandbytes", "accelerate"], check=False)
        env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "TOKENIZERS_PARALLELISM": "false"}
        env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "TOKENIZERS_PARALLELISM": "false"}
        p0 = subprocess.Popen([sys.executable, __file__, "gpu0"], env=env0)
        p1 = subprocess.Popen([sys.executable, __file__, "gpu1"], env=env1)
        rc0, rc1 = p0.wait(), p1.wait()
        print(f"Wave 2 LLM finished rc0={rc0}, rc1={rc1}", flush=True)
        if rc0 != 0 and rc1 != 0:
            sys.exit(1)
