"""Track 2A (Kaggle T4 x2): Fine-tune Instruct LLMs via Next-Token Logit Distribution ('1'..'5') QLoRA.

Runs two diverse Instruct LLM families in parallel on GPU 0 and GPU 1 across all 6 strict Handoff stages:
  - dev0..dev3: trained ONLY on the other 3 dev folds (non-ICLP, zero confirmation leakage)
  - confirmation: trained on all 4 dev folds (non-ICLP)
  - full: trained on ALL 2,038 non-ICLP training papers (2 seeds bagged for low-variance Test.csv predictions)

Loss: 0.5 * CE(label_smoothing=0.05) + 1.0 * Ordinal_CDF_BCE + 1.0 * Binary_BCE(P(y>1), I[y>1])
Outputs per model: oof_<tag>.csv (id, stage, pred_gain, pred_pgood, p1..p5) and test_<tag>.csv (full & bag).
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
        "tag": "qwen25_7b_logit",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "fallback_model": "Qwen/Qwen2.5-3B-Instruct",
        "use_4bit": True,
        "lr": 1.2e-4,
        "epochs": 3,
        "bs": 8,
        "grad_accum": 2,
        "lora_r": 16,
        "lora_alpha": 32,
        "max_len": 160,
        "seed": 42,
        "full_seeds": [42, 142],
        "prompt_style": "gloss",
    },
    {
        "tag": "qwen3_8b_logit",
        "model": "Qwen/Qwen3-8B",
        "fallback_model": "Qwen/Qwen3-4B",
        "use_4bit": True,
        "lr": 1.0e-4,
        "epochs": 3,
        "bs": 8,
        "grad_accum": 2,
        "lora_r": 16,
        "lora_alpha": 32,
        "max_len": 160,
        "seed": 77,
        "full_seeds": [77, 177],
        "prompt_style": "gloss",
    },
]

GPU1_JOBS = [
    {
        "tag": "qwen3_4b_logit",
        "model": "Qwen/Qwen3-4B",
        "fallback_model": "Qwen/Qwen2.5-3B-Instruct",
        "use_4bit": False,
        "lr": 1.2e-4,
        "epochs": 3,
        "bs": 8,
        "grad_accum": 2,
        "lora_r": 16,
        "lora_alpha": 32,
        "max_len": 160,
        "seed": 101,
        "full_seeds": [101, 201],
        "prompt_style": "gloss",
    },
    {
        "tag": "qwen25_7b_title_logit",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "fallback_model": "Qwen/Qwen2.5-3B-Instruct",
        "use_4bit": True,
        "lr": 1.2e-4,
        "epochs": 3,
        "bs": 8,
        "grad_accum": 2,
        "lora_r": 16,
        "lora_alpha": 32,
        "max_len": 128,
        "seed": 202,
        "full_seeds": [202, 302],
        "prompt_style": "title_only",
    },
]


def format_prompt(row, style: str = "gloss") -> str:
    authors = str(row.authors)[:120] if str(row.authors) else "Unknown"
    if style == "gloss":
        return (
            "Rate this computer science researcher's reading priority from 1 (skip) to 5 (must read).\n"
            f"Venue: {str(row.venue).upper()} ({row.year})\n"
            f"Title: {row.title}\n"
            f"Authors: {authors}\n"
            f"Topic: {row.gloss}\n"
            "Rating (1-5): "
        )
    return (
        "Rate this computer science researcher's reading priority from 1 (skip) to 5 (must read).\n"
        f"Venue: {str(row.venue).upper()} ({row.year})\n"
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
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    bnb_ok = False
    try:
        from transformers import BitsAndBytesConfig
        import bitsandbytes  # noqa: F401
        bnb_ok = True
        print(f"[{worker_name}] bitsandbytes available!", flush=True)
    except Exception as e:
        print(f"[{worker_name}] bitsandbytes unavailable ({e}); will use fp16 fallback.", flush=True)

    data_dir = find_data_dir()
    train = pd.read_csv(data_dir / "train_boost.csv", keep_default_na=False)
    test = pd.read_csv(data_dir / "test_boost.csv", keep_default_na=False)
    train["Label"] = train["Label"].astype(int)

    dev_str = "cuda"
    gain_vec = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=dev_str)

    def get_digit_ids(tok) -> list[int]:
        ids = []
        for d in ("1", "2", "3", "4", "5"):
            enc = tok.encode(d, add_special_tokens=False)
            assert len(enc) == 1, f"Digit {d} encoded to {enc}"
            ids.append(enc[0])
        return ids

    def build_model(cfg: dict):
        use_4bit = cfg["use_4bit"] and bnb_ok
        model_name = cfg["model"] if (not cfg["use_4bit"] or bnb_ok) else cfg["fallback_model"]
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        tok.padding_side = "right"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        digit_ids = get_digit_ids(tok)

        if use_4bit:
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=qcfg,
                device_map={"": 0},
                trust_remote_code=True,
            )
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map={"": 0},
                trust_remote_code=True,
            )
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()

        model.config.use_cache = False
        model.config.pad_token_id = tok.pad_token_id
        lora_cfg = LoraConfig(
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        return model, tok, digit_ids, model_name

    def make_loader(tok, texts, labels=None, bs=8, max_len=160, shuffle=False):
        ix = np.arange(len(texts))

        def collate(batch_ix):
            enc = tok(
                [texts[i] for i in batch_ix],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            if labels is not None:
                enc["y"] = torch.tensor([labels[i] for i in batch_ix], dtype=torch.long)
            return enc

        return DataLoader(ix, batch_size=bs, shuffle=shuffle, collate_fn=collate)

    def extract_5_logits(model, input_ids, attention_mask, digit_ids_t):
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        last_pos = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        last_logits = out.logits[batch_idx, last_pos]
        return last_logits[:, digit_ids_t].float()

    def ordinal_hybrid_loss(logits_5: torch.Tensor, y_int: torch.Tensor) -> torch.Tensor:
        # y_int in {1, 2, 3, 4, 5}
        y_cls = y_int - 1
        loss_ce = F.cross_entropy(logits_5, y_cls, label_smoothing=0.05)
        probs = F.softmax(logits_5, dim=-1)
        # Cumulative P(y > k) for k = 1, 2, 3, 4
        # c_pred[:, 0] = P(y>=2) = 1 - p1, c_pred[:, 1] = P(y>=3), c_pred[:, 2] = P(y>=4), c_pred[:, 3] = P(y>=5)
        c_pred = torch.flip(torch.cumsum(torch.flip(probs[:, 1:], dims=[1]), dim=1), dims=[1]).clamp(1e-6, 1.0 - 1e-6)
        thresholds = torch.tensor([1, 2, 3, 4], device=logits_5.device).unsqueeze(0)
        c_true = (y_int.unsqueeze(1) > thresholds).float()
        loss_ord = F.binary_cross_entropy(c_pred, c_true)
        # Extra emphasis on the critical binary boundary y=1 vs y>1 (87.5% of Oracle H gap!)
        p_good = (1.0 - probs[:, 0]).clamp(1e-6, 1.0 - 1e-6)
        loss_bin = F.binary_cross_entropy(p_good, (y_int > 1).float())
        return 0.5 * loss_ce + 1.0 * loss_ord + 1.0 * loss_bin

    @torch.no_grad()
    def predict_probs(model, tok, digit_ids_t, texts, max_len=160, bs=16) -> np.ndarray:
        model.eval()
        all_p = []
        for batch in make_loader(tok, texts, labels=None, bs=bs, max_len=max_len, shuffle=False):
            input_ids = batch["input_ids"].to(dev_str)
            attention_mask = batch["attention_mask"].to(dev_str)
            with torch.autocast("cuda", dtype=torch.float16):
                logits_5 = extract_5_logits(model, input_ids, attention_mask, digit_ids_t)
            probs = F.softmax(logits_5, dim=-1).cpu().numpy()
            all_p.append(probs)
        return np.vstack(all_p)

    def fit_and_predict(cfg, tr_texts, tr_y, pred_text_lists, seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model, tok, digit_ids, actual_model = build_model(cfg)
        digit_ids_t = torch.tensor(digit_ids, dtype=torch.long, device=dev_str)
        dl = make_loader(tok, tr_texts, tr_y, bs=cfg["bs"], max_len=cfg["max_len"], shuffle=True)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01)
        grad_accum = cfg["grad_accum"]
        total_steps = max(1, (len(dl) + grad_accum - 1) // grad_accum) * cfg["epochs"]
        sch = get_cosine_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
        scaler = torch.amp.GradScaler("cuda")

        for ep in range(cfg["epochs"]):
            model.train()
            opt.zero_grad()
            ep_loss = 0.0
            for step, batch in enumerate(dl):
                input_ids = batch["input_ids"].to(dev_str)
                attention_mask = batch["attention_mask"].to(dev_str)
                yy = batch["y"].to(dev_str)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits_5 = extract_5_logits(model, input_ids, attention_mask, digit_ids_t)
                loss = ordinal_hybrid_loss(logits_5.float(), yy) / grad_accum
                scaler.scale(loss).backward()
                ep_loss += float(loss.item()) * grad_accum
                if (step + 1) % grad_accum == 0 or (step + 1) == len(dl):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
                    sch.step()
        preds = [predict_probs(model, tok, digit_ids_t, texts, max_len=cfg["max_len"]) for texts in pred_text_lists]
        del model, opt, sch, scaler
        torch.cuda.empty_cache()
        return preds, actual_model

    log = []
    non_iclp_mask = (train["venue"].values != "iclp")
    st_arr = train["handoff_stage"].values

    for cfg in jobs:
        t0 = time.time()
        tag = cfg["tag"]
        tr_prompts = [format_prompt(r, cfg["prompt_style"]) for r in train.itertuples()]
        te_prompts = [format_prompt(r, cfg["prompt_style"]) for r in test.itertuples()]
        y_all = train["Label"].values

        oof_probs = np.full((len(train), 5), np.nan, dtype=np.float64)
        te_bag_probs = np.zeros((len(test), 5), dtype=np.float64)
        te_full_probs = np.zeros((len(test), 5), dtype=np.float64)
        actual_model = cfg["model"]

        try:
            # 1. dev0..dev3 (strictly excluding confirmation!) + confirmation (trained on all dev)
            for s_idx, stage in enumerate(("dev0", "dev1", "dev2", "dev3", "confirmation")):
                ts = time.time()
                if stage == "confirmation":
                    tr_m = (st_arr != "confirmation") & non_iclp_mask
                else:
                    tr_m = (st_arr != stage) & (st_arr != "confirmation") & non_iclp_mask
                va_m = (st_arr == stage) & non_iclp_mask
                tr_idx = np.flatnonzero(tr_m)
                va_idx = np.flatnonzero(va_m)
                # Group safety check
                assert not (set(train["group"].values[tr_idx]) & set(train["group"].values[va_idx]))

                (va_p, te_p), actual_model = fit_and_predict(
                    cfg,
                    [tr_prompts[i] for i in tr_idx],
                    y_all[tr_idx],
                    [[tr_prompts[i] for i in va_idx], te_prompts],
                    seed=cfg["seed"] + s_idx,
                )
                oof_probs[va_idx] = va_p
                te_bag_probs += te_p / 5.0

                va_gain = va_p @ np.array([0.0, 0.25, 0.5, 0.75, 1.0])
                va_pgood = 1.0 - va_p[:, 0]
                auc = roc_auc_score((y_all[va_idx] > 1).astype(int), va_pgood)
                rho = spearmanr(va_gain, y_all[va_idx]).statistic
                print(f"[{worker_name}] {tag} {stage}: AUC(y>1)={auc:.4f} rho={rho:.4f} ({time.time() - ts:.0f}s)", flush=True)

            # 2. Full refit on ALL 2,038 non-ICLP rows (bagged across full_seeds)
            full_idx = np.flatnonzero(non_iclp_mask)
            for f_seed in cfg["full_seeds"]:
                ts = time.time()
                (te_p,), actual_model = fit_and_predict(
                    cfg,
                    [tr_prompts[i] for i in full_idx],
                    y_all[full_idx],
                    [te_prompts],
                    seed=f_seed,
                )
                te_full_probs += te_p / len(cfg["full_seeds"])
                print(f"[{worker_name}] {tag} full(seed={f_seed}): done ({time.time() - ts:.0f}s)", flush=True)

            # Save OOF (non-ICLP rows = 2,038) and Test (596 rows)
            valid_ix = np.flatnonzero(non_iclp_mask)
            p_v = oof_probs[valid_ix]
            gain_v = p_v @ np.array([0.0, 0.25, 0.5, 0.75, 1.0])
            pgood_v = 1.0 - p_v[:, 0]
            oof_df = pd.DataFrame({
                "id": train["id"].values[valid_ix],
                "stage": train["handoff_stage"].values[valid_ix],
                "pred_gain": gain_v,
                "pred_pgood": pgood_v,
                "p1": p_v[:, 0], "p2": p_v[:, 1], "p3": p_v[:, 2], "p4": p_v[:, 3], "p5": p_v[:, 4],
            })
            oof_df.to_csv(OUT / f"oof_{tag}.csv", index=False)

            w_gain = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
            te_df = pd.DataFrame({
                "id": test["id"].values,
                "pred_gain_full": te_full_probs @ w_gain,
                "pred_pgood_full": 1.0 - te_full_probs[:, 0],
                "pred_gain_bag": te_bag_probs @ w_gain,
                "pred_pgood_bag": 1.0 - te_bag_probs[:, 0],
                "p1": te_full_probs[:, 0], "p2": te_full_probs[:, 1], "p3": te_full_probs[:, 2],
                "p4": te_full_probs[:, 3], "p5": te_full_probs[:, 4],
            })
            te_df.to_csv(OUT / f"test_{tag}.csv", index=False)

            dev_m = oof_df["stage"].values != "confirmation"
            y_dev = y_all[valid_ix][dev_m]
            dev_auc = roc_auc_score((y_dev > 1).astype(int), pgood_v[dev_m])
            dev_rho = spearmanr(gain_v[dev_m], y_dev).statistic
            entry = {
                "tag": tag, "actual_model": actual_model, "dev_auc": float(dev_auc),
                "dev_spearman": float(dev_rho), "seconds": float(time.time() - t0),
            }
            log.append(entry)
            print(f"[{worker_name}] SAVED {tag}: {entry}", flush=True)
            (OUT / f"log_{worker_name}.json").write_text(json.dumps(log, indent=2))
        except Exception as e:
            import traceback
            print(f"[{worker_name}] FAILED {tag}: {e}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker = sys.argv[1]
        run_worker({"gpu0": GPU0_JOBS, "gpu1": GPU1_JOBS}[worker], worker)
    else:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft", "bitsandbytes", "accelerate"], check=False)
        env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "TOKENIZERS_PARALLELISM": "false"}
        env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "TOKENIZERS_PARALLELISM": "false"}
        p0 = subprocess.Popen([sys.executable, __file__, "gpu0"], env=env0)
        p1 = subprocess.Popen([sys.executable, __file__, "gpu1"], env=env1)
        rc0 = p0.wait()
        rc1 = p1.wait()
        print(f"Workers finished with return codes gpu0={rc0}, gpu1={rc1}", flush=True)
        if rc0 != 0 and rc1 != 0:
            sys.exit(1)
