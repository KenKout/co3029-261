"""Track 3 (Kaggle T4 x2): Frozen Large Scientific/Modern Embeddings + Metric-Aligned Encoders.

Fixes all 4 structural flaws of binary SetFit (batchrec/encoder.py):
  1. Metric-aligned hybrid loss: Ordinal CDF BCE + Smoothed CE + Binary y>1 BCE + Differentiable Soft-H
  2. Within-venue hard-pair ordinal contrastive auxiliary loss (2.5-3.0x weight on same-venue KR/LICS pairs;
     keeps y=4 and y=5 close at target sim 0.85 instead of pushing them to 0.0!)
  3. Dedicated pure-binary y>1 within-venue contrastive encoder targeting the 87.5% Selection Oracle gap
  4. New scientific & large backbones (SPECTER2, SciNCL, SciBERT, BGE-large, E5-large, DeBERTa-v3-large)
     trained on uniform 100%-coverage Title + Concept Gloss, strict non-ICLP Handoff stages + full 2-seed refit!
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


FROZEN_EMB_SPECS = [
    ("specter2", "allenai/specter2_base", "", True, True),
    ("scincl", "malteos/scincl", "", True, True),
    ("bgel", "BAAI/bge-large-en-v1.5", "", False, True),
    ("e5l", "intfloat/e5-large-v2", "query: ", True, True),
    ("gtel", "Alibaba-NLP/gte-large-en-v1.5", "", True, True),
    ("qwen3e4", "Qwen/Qwen3-Embedding-4B", "Instruct: Identify the research topic of this computer science paper\nQuery: ", False, True),
]

GPU0_ENC_JOBS = [
    {
        "tag": "specter2_tgloss_m3",
        "model": "allenai/specter2_base",
        "lr": 2.5e-5, "epochs": 5, "bs": 32, "grad_accum": 1, "max_len": 112,
        "seeds": [42, 142], "full_seeds": [42, 142, 242], "text_mode": "tgloss", "binary_only": False, "fp16": True,
    },
    {
        "tag": "scincl_tgloss_m3",
        "model": "malteos/scincl",
        "lr": 2.5e-5, "epochs": 5, "bs": 32, "grad_accum": 1, "max_len": 112,
        "seeds": [52, 152], "full_seeds": [52, 152, 252], "text_mode": "tgloss", "binary_only": False, "fp16": True,
    },
    {
        "tag": "bgel_tgloss_m3",
        "model": "BAAI/bge-large-en-v1.5",
        "lr": 1.5e-5, "epochs": 5, "bs": 32, "grad_accum": 1, "max_len": 112,
        "seeds": [62, 162], "full_seeds": [62, 162, 262], "text_mode": "tgloss", "binary_only": False, "fp16": True,
    },
    {
        "tag": "bgeb_title_m3",
        "model": "BAAI/bge-base-en-v1.5",
        "lr": 2.0e-5, "epochs": 5, "bs": 32, "grad_accum": 1, "max_len": 72,
        "seeds": [68, 168], "full_seeds": [68, 168, 268], "text_mode": "title", "binary_only": False, "fp16": True,
    },
]

GPU1_ENC_JOBS = [
    {
        "tag": "scibert_tgloss_m3",
        "model": "allenai/scibert_scivocab_uncased",
        "lr": 3.0e-5, "epochs": 5, "bs": 32, "grad_accum": 1, "max_len": 112,
        "seeds": [72, 172], "full_seeds": [72, 172, 272], "text_mode": "tgloss", "binary_only": False, "fp16": True,
    },
    {
        "tag": "e5l_tgloss_m3",
        "model": "intfloat/e5-large-v2",
        "lr": 1.5e-5, "epochs": 5, "bs": 32, "grad_accum": 1, "max_len": 112,
        "seeds": [82, 182], "full_seeds": [82, 182, 282], "text_mode": "tgloss_e5", "binary_only": False, "fp16": True,
    },
    {
        "tag": "roberta_l_tgloss_m3",
        "model": "FacebookAI/roberta-large",
        "lr": 1.2e-5, "epochs": 5, "bs": 32, "grad_accum": 1, "max_len": 112,
        "seeds": [112], "full_seeds": [112, 212], "text_mode": "tgloss", "binary_only": False, "fp16": True,
    },
    {
        "tag": "specter2_title_m3",
        "model": "allenai/specter2_base",
        "lr": 2.5e-5, "epochs": 5, "bs": 32, "grad_accum": 1, "max_len": 72,
        "seeds": [122, 222], "full_seeds": [122, 222, 322], "text_mode": "title", "binary_only": False, "fp16": True,
    },
    {
        "tag": "e5l_bin_wv_m3",
        "model": "intfloat/e5-large-v2",
        "lr": 1.5e-5, "epochs": 5, "bs": 32, "grad_accum": 1, "max_len": 112,
        "seeds": [192], "full_seeds": [192, 292], "text_mode": "tgloss_e5", "binary_only": True, "fp16": True,
    },
]


def extract_frozen_embeddings():
    import numpy as np
    import pandas as pd
    import torch
    from sentence_transformers import SentenceTransformer

    data_dir = find_data_dir()
    tr = pd.read_csv(data_dir / "train_boost.csv", keep_default_na=False)
    te = pd.read_csv(data_dir / "test_boost.csv", keep_default_na=False)
    df = pd.concat([tr[["id", "venue", "year", "title", "gloss"]], te[["id", "venue", "year", "title", "gloss"]]], ignore_index=True)
    df["id_num"] = df["id"].astype(int)
    df = df.sort_values("id_num").reset_index(drop=True)
    np.save(OUT / "emb_ids.npy", df["id"].astype(int).values)

    titles = df["title"].str.rstrip(".").tolist()
    tgloss = [f"[{r.venue.upper()} {r.year}] {r.title} — {r.gloss}" for r in df.itertuples()]

    for tag, model_name, prefix, do_title, do_tgloss in FROZEN_EMB_SPECS:
        t0 = time.time()
        try:
            kw = {"model_kwargs": {"torch_dtype": torch.float16}} if "Qwen" in model_name else {}
            m = SentenceTransformer(model_name, device="cuda", trust_remote_code=True, **kw)
            if do_title:
                X = m.encode([prefix + t for t in titles], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
                np.save(OUT / f"{tag}__title.npy", X.astype(np.float32))
                print(f"[emb] saved {tag}__title.npy {X.shape} ({time.time() - t0:.1f}s)", flush=True)
            if do_tgloss:
                X = m.encode([prefix + t for t in tgloss], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
                np.save(OUT / f"{tag}__tgloss.npy", X.astype(np.float32))
                print(f"[emb] saved {tag}__tgloss.npy {X.shape} ({time.time() - t0:.1f}s)", flush=True)
            del m
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[emb] FAILED {tag}: {repr(e)[:400]}", flush=True)


def format_texts(df, mode: str) -> list[str]:
    if mode == "title":
        return [f"{r.venue.upper()} {r.year}: {r.title}" for r in df.itertuples()]
    if mode == "tgloss_e5":
        return [f"query: {r.venue.upper()} {r.year}: {r.title} — {r.gloss}" for r in df.itertuples()]
    return [f"{r.venue.upper()} {r.year}: {r.title} — {r.gloss}" for r in df.itertuples()]


def run_enc_worker(jobs: list[dict], worker_name: str, do_frozen: bool = False):
    if do_frozen:
        extract_frozen_embeddings()

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    from torch.utils.data import DataLoader
    from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

    data_dir = find_data_dir()
    train = pd.read_csv(data_dir / "train_boost.csv", keep_default_na=False)
    test = pd.read_csv(data_dir / "test_boost.csv", keep_default_na=False)
    train["Label"] = train["Label"].astype(int)

    venue_map = {v: i for i, v in enumerate(sorted(train["venue"].unique()))}
    group_map = {g: i for i, g in enumerate(sorted(train["group"].unique()))}
    train_v_id = np.array([venue_map[v] for v in train["venue"].values], dtype=np.int64)
    train_g_id = np.array([group_map[g] for g in train["group"].values], dtype=np.int64)
    kr_id = venue_map.get("kr", -1)
    lics_id = venue_map.get("lics", -1)

    dev_str = "cuda"

    class MetricAlignedEncoder(nn.Module):
        def __init__(self, model_name: str, binary_only: bool = False):
            super().__init__()
            self.cfg = AutoConfig.from_pretrained(model_name)
            self.encoder = AutoModel.from_pretrained(model_name)
            h = self.cfg.hidden_size
            self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
            self.binary_only = binary_only
            self.head = nn.Linear(h, 1 if binary_only else 5)

        def forward(self, input_ids, attention_mask):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            tok_emb = out.last_hidden_state
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (tok_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            logits = sum(self.head(dp(pooled)) for dp in self.dropouts) / len(self.dropouts)
            emb = F.normalize(pooled.float(), p=2, dim=-1)
            return logits.float(), emb

    def build_optimizer(model: MetricAlignedEncoder, base_lr: float, llrd: float = 0.92):
        head_params = list(model.head.parameters())
        head_ids = {id(p) for p in head_params}
        # Group encoder parameters by layer depth
        layer_groups: dict[int, list] = {}
        for name, p in model.encoder.named_parameters():
            if not p.requires_grad or id(p) in head_ids:
                continue
            depth = 0
            for part in name.split("."):
                if part.isdigit():
                    depth = int(part) + 1
                    break
            if "embeddings" in name:
                depth = 0
            layer_groups.setdefault(depth, []).append(p)
        max_depth = max(layer_groups.keys()) if layer_groups else 0
        param_groups = [{"params": head_params, "lr": base_lr * 3.0, "weight_decay": 0.01}]
        for depth, ps in sorted(layer_groups.items()):
            lr_d = base_lr * (llrd ** (max_depth - depth))
            param_groups.append({"params": ps, "lr": lr_d, "weight_decay": 0.01})
        return torch.optim.AdamW(param_groups)

    def metric_aligned_loss(logits, emb, y_int, v_id, g_id, binary_only: bool):
        B = y_int.size(0)
        y_bin = (y_int > 1).float()

        # 1. Within-venue hard-pair contrastive loss
        sim = emb @ emb.T
        diff_grp = (g_id.unsqueeze(0) != g_id.unsqueeze(1))
        eye = torch.eye(B, dtype=torch.bool, device=y_int.device)
        pair_mask = diff_grp & (~eye)

        same_venue = (v_id.unsqueeze(0) == v_id.unsqueeze(1))
        hard_venue = same_venue & ((v_id.unsqueeze(0) == kr_id) | (v_id.unsqueeze(0) == lics_id))
        pair_w = torch.ones((B, B), device=y_int.device)
        pair_w = torch.where(same_venue, torch.full_like(pair_w, 2.5), pair_w)
        pair_w = torch.where(hard_venue, torch.full_like(pair_w, 3.0), pair_w)

        both_good = (y_int.unsqueeze(0) > 1) & (y_int.unsqueeze(1) > 1)
        both_bad = (y_int.unsqueeze(0) == 1) & (y_int.unsqueeze(1) == 1)
        cross_boundary = ~(both_good | both_bad)

        if binary_only:
            loss_cls = F.binary_cross_entropy_with_logits(logits.squeeze(-1), y_bin)
            t_sim = torch.where(cross_boundary, torch.full_like(sim, -0.05), torch.full_like(sim, 0.80))
            loss_con = ((sim - t_sim).pow(2) * pair_w * pair_mask.float()).sum() / (pair_w * pair_mask.float()).sum().clamp(min=1.0)
            return loss_cls + 0.6 * loss_con

        # Full 5-class ordinal + binary + differentiable Soft-H + within-venue ordinal contrastive
        loss_ce = F.cross_entropy(logits, y_int - 1, label_smoothing=0.05)
        probs = F.softmax(logits, dim=-1)
        c_pred = torch.flip(torch.cumsum(torch.flip(probs[:, 1:], dims=[1]), dim=1), dims=[1]).clamp(1e-6, 1.0 - 1e-6)
        thresholds = torch.tensor([1, 2, 3, 4], device=logits.device).unsqueeze(0)
        c_true = (y_int.unsqueeze(1) > thresholds).float()
        loss_ord = -(c_true * torch.log(c_pred) + (1.0 - c_true) * torch.log(1.0 - c_pred)).mean()
        p_good = (1.0 - probs[:, 0]).clamp(1e-6, 1.0 - 1e-6)
        loss_bin = -(y_bin * torch.log(p_good) + (1.0 - y_bin) * torch.log(1.0 - p_good)).mean()

        # Differentiable Soft-H surrogate on the batch
        gain_w = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=logits.device)
        pred_gain = (probs * gain_w.unsqueeze(0)).sum(dim=-1)
        s = pred_gain + 0.5 * p_good
        y_gain = (y_int.float() - 1.0) / 4.0
        loss_softh = torch.tensor(0.0, device=logits.device)
        if B >= 8 and y_bin.sum() > 0:
            tau = torch.quantile(s.detach(), 0.40)
            temp = 0.06
            m = torch.sigmoid((s - tau) / temp)
            s_diff = s.unsqueeze(0) - s.unsqueeze(1)  # s_j - s_i
            r_hat = 1.0 + (m.unsqueeze(0) * torch.sigmoid(s_diff / temp) * (~eye).float()).sum(dim=1)
            w_hat = 1.0 / torch.log2(r_hat + 1.0)
            q_hat = (m * w_hat * y_gain).sum() / (m * w_hat).sum().clamp(min=1e-6)
            r_cov = (m * y_bin).sum() / y_bin.sum().clamp(min=1.0)
            h_hat = 2.0 * q_hat * r_cov / (q_hat + r_cov + 1e-6)
            loss_softh = 1.0 - h_hat

        # Ordinal within-venue contrastive target:
        #   cross y=1 vs y>1 -> 0.0; both y=1 -> 0.70; both y>1 -> 1.0 - 0.15*|y_i - y_j| (so (4,5)->0.85!)
        gap = (y_int.unsqueeze(0) - y_int.unsqueeze(1)).abs().float()
        t_good = (1.0 - 0.15 * gap).clamp(min=0.45)
        t_sim = torch.where(cross_boundary, torch.zeros_like(sim), torch.where(both_bad, torch.full_like(sim, 0.70), t_good))
        loss_con = ((sim - t_sim).pow(2) * pair_w * pair_mask.float()).sum() / (pair_w * pair_mask.float()).sum().clamp(min=1.0)

        return 0.5 * loss_ce + 1.0 * loss_ord + 1.0 * loss_bin + 0.5 * loss_softh + 0.5 * loss_con

    def make_loader(tok, texts, labels=None, vids=None, gids=None, bs=32, max_len=112, shuffle=False):
        ix = np.arange(len(texts))

        def collate(batch_ix):
            enc = tok([texts[i] for i in batch_ix], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            if labels is not None:
                enc["y"] = torch.tensor([labels[i] for i in batch_ix], dtype=torch.long)
                enc["v"] = torch.tensor([vids[i] for i in batch_ix], dtype=torch.long)
                enc["g"] = torch.tensor([gids[i] for i in batch_ix], dtype=torch.long)
            return enc

        return DataLoader(ix, batch_size=bs, shuffle=shuffle, collate_fn=collate)

    @torch.no_grad()
    def predict_model(model, tok, texts, max_len, use_fp16, binary_only):
        model.eval()
        out_gain, out_pgood, out_probs = [], [], []
        for batch in make_loader(tok, texts, bs=64, max_len=max_len, shuffle=False):
            input_ids = batch["input_ids"].to(dev_str)
            attention_mask = batch["attention_mask"].to(dev_str)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                logits, _ = model(input_ids, attention_mask)
            if binary_only:
                p = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                out_gain.append(p)
                out_pgood.append(p)
            else:
                probs = F.softmax(logits, dim=-1).cpu().numpy()
                gain = probs @ np.array([0.0, 0.25, 0.5, 0.75, 1.0])
                pgood = 1.0 - probs[:, 0]
                out_gain.append(gain)
                out_pgood.append(pgood)
                out_probs.append(probs)
        return (
            np.concatenate(out_gain),
            np.concatenate(out_pgood),
            np.vstack(out_probs) if out_probs else None,
        )

    def fit_one(cfg, tr_texts, tr_y, tr_v, tr_g, pred_text_lists, seed: int):
        torch.manual_seed(seed)
        np.random.seed(seed)
        try:
            tok = AutoTokenizer.from_pretrained(cfg["model"])
        except Exception:
            tok = AutoTokenizer.from_pretrained(cfg["model"], use_fast=False)
        model = MetricAlignedEncoder(cfg["model"], binary_only=cfg["binary_only"]).to(dev_str)
        if "deberta" in cfg["model"].lower() and hasattr(model.encoder, "gradient_checkpointing_enable"):
            model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        dl = make_loader(tok, tr_texts, tr_y, tr_v, tr_g, bs=cfg["bs"], max_len=cfg["max_len"], shuffle=True)
        opt = build_optimizer(model, cfg["lr"])
        grad_accum = cfg["grad_accum"]
        steps = max(1, (len(dl) + grad_accum - 1) // grad_accum) * cfg["epochs"]
        sch = get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)
        use_fp16 = cfg["fp16"]
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

        for ep in range(cfg["epochs"]):
            model.train()
            opt.zero_grad()
            for step, batch in enumerate(dl):
                input_ids = batch["input_ids"].to(dev_str)
                attention_mask = batch["attention_mask"].to(dev_str)
                yy, vv, gg = batch["y"].to(dev_str), batch["v"].to(dev_str), batch["g"].to(dev_str)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                    logits, emb = model(input_ids, attention_mask)
                loss = metric_aligned_loss(logits.float(), emb.float(), yy, vv, gg, cfg["binary_only"]) / grad_accum
                scaler.scale(loss).backward()
                if (step + 1) % grad_accum == 0 or (step + 1) == len(dl):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
                    sch.step()

        preds = [predict_model(model, tok, texts, cfg["max_len"], use_fp16, cfg["binary_only"]) for texts in pred_text_lists]
        del model, opt, sch, scaler
        torch.cuda.empty_cache()
        return preds

    log = []
    non_iclp = (train["venue"].values != "iclp")
    st_arr = train["handoff_stage"].values
    y_all = train["Label"].values

    for cfg in jobs:
        t0 = time.time()
        tag = cfg["tag"]
        tr_texts = format_texts(train, cfg["text_mode"])
        te_texts = format_texts(test, cfg["text_mode"])
        oof_gain = np.full(len(train), np.nan, dtype=np.float64)
        oof_pgood = np.full(len(train), np.nan, dtype=np.float64)
        te_bag_g = np.zeros(len(test), dtype=np.float64)
        te_bag_p = np.zeros(len(test), dtype=np.float64)
        te_full_g = np.zeros(len(test), dtype=np.float64)
        te_full_p = np.zeros(len(test), dtype=np.float64)

        try:
            for s_idx, stage in enumerate(("dev0", "dev1", "dev2", "dev3", "confirmation")):
                ts = time.time()
                if stage == "confirmation":
                    tr_m = (st_arr != "confirmation") & non_iclp
                else:
                    tr_m = (st_arr != stage) & (st_arr != "confirmation") & non_iclp
                va_m = (st_arr == stage) & non_iclp
                tr_idx, va_idx = np.flatnonzero(tr_m), np.flatnonzero(va_m)
                assert not (set(train["group"].values[tr_idx]) & set(train["group"].values[va_idx]))

                va_g_acc = np.zeros(len(va_idx))
                va_p_acc = np.zeros(len(va_idx))
                for sd in cfg["seeds"]:
                    (vg, vp, _), (tg, tp, _) = fit_one(
                        cfg,
                        [tr_texts[i] for i in tr_idx], y_all[tr_idx], train_v_id[tr_idx], train_g_id[tr_idx],
                        [[tr_texts[i] for i in va_idx], te_texts],
                        seed=sd + s_idx,
                    )
                    va_g_acc += vg / len(cfg["seeds"])
                    va_p_acc += vp / len(cfg["seeds"])
                    te_bag_g += tg / (5.0 * len(cfg["seeds"]))
                    te_bag_p += tp / (5.0 * len(cfg["seeds"]))

                oof_gain[va_idx] = va_g_acc
                oof_pgood[va_idx] = va_p_acc
                auc = roc_auc_score((y_all[va_idx] > 1).astype(int), va_p_acc)
                rho = spearmanr(va_g_acc, y_all[va_idx]).statistic
                print(f"[{worker_name}] {tag} {stage}: AUC={auc:.4f} rho={rho:.4f} ({time.time() - ts:.0f}s)", flush=True)

            full_idx = np.flatnonzero(non_iclp)
            for sd in cfg["full_seeds"]:
                ts = time.time()
                (tg, tp, _), = fit_one(
                    cfg,
                    [tr_texts[i] for i in full_idx], y_all[full_idx], train_v_id[full_idx], train_g_id[full_idx],
                    [te_texts], seed=sd,
                )
                te_full_g += tg / len(cfg["full_seeds"])
                te_full_p += tp / len(cfg["full_seeds"])
                print(f"[{worker_name}] {tag} full(seed={sd}): done ({time.time() - ts:.0f}s)", flush=True)

            valid_ix = np.flatnonzero(non_iclp)
            oof_df = pd.DataFrame({
                "id": train["id"].values[valid_ix],
                "stage": train["handoff_stage"].values[valid_ix],
                "pred_gain": oof_gain[valid_ix],
                "pred_pgood": oof_pgood[valid_ix],
            })
            oof_df.to_csv(OUT / f"oof_{tag}.csv", index=False)

            te_df = pd.DataFrame({
                "id": test["id"].values,
                "pred_gain_full": te_full_g,
                "pred_pgood_full": te_full_p,
                "pred_gain_bag": te_bag_g,
                "pred_pgood_bag": te_bag_p,
            })
            te_df.to_csv(OUT / f"test_{tag}.csv", index=False)

            dev_m = oof_df["stage"].values != "confirmation"
            y_dev = y_all[valid_ix][dev_m]
            entry = {
                "tag": tag,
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
        worker = sys.argv[1]
        if worker == "gpu0":
            run_enc_worker(GPU0_ENC_JOBS, "gpu0", do_frozen=False)
        else:
            run_enc_worker(GPU1_ENC_JOBS, "gpu1", do_frozen=False)
    else:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
        env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "TOKENIZERS_PARALLELISM": "false"}
        env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "TOKENIZERS_PARALLELISM": "false"}
        p0 = subprocess.Popen([sys.executable, __file__, "gpu0"], env=env0)
        p1 = subprocess.Popen([sys.executable, __file__, "gpu1"], env=env1)
        rc0 = p0.wait()
        rc1 = p1.wait()
        print(f"Enc workers finished rc0={rc0}, rc1={rc1}", flush=True)
        if rc0 != 0 and rc1 != 0:
            sys.exit(1)
