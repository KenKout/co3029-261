"""GPU Wave 2 (Kaggle T4 x2): Frozen Pure-Title SOTA Embeddings + 2-Stage Asymmetric Within-Venue SetFit + Clean MetricAligned Encoders.

Key Wave 2 upgrades (from DeepInvestigator audit):
  1. Pure clean `sub_venue_label (year): title` input (NO synthetic gloss noise!).
  2. Part 0: Frozen pure-title embeddings from BAAI/bge-m3, mixedbread-ai/mxbai-embed-large-v1, Qwen/Qwen3-Embedding-8B.
  3. 2-Stage Asymmetric Boundary-Preserving Within-Venue Contrastive SetFit + 5-Class Logistic:
     - 60% same-venue pairs + 40% global pairs (strictly different paper groups)
     - Target sim: 0.0 across y=1 vs y>1; 0.75 inside y=1; 1.0 - 0.12*|y_i - y_j| inside y>1 (keeps 4 & 5 close at 0.88!)
     - Stage 2 head: L2 5-Class Multinomial Logistic on L2-normalized embeddings -> E[gain] & P(y>1) = 1 - P(y=1)!
  4. 1-Stage Clean Split-SubVenue MetricAlignedEncoder (Ordinal + CE + Binary + Soft-H + WV Contrastive, NO binary_only).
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
    {"kind": "setfit_asym", "tag": "setfit_asym_specter2", "model": "allenai/specter2_base",
     "lr": 2.0e-5, "epochs": 1, "pairs_per_row": 16, "bs": 32, "max_len": 80, "seeds": [42, 142], "full_seeds": [42, 142, 242], "prefix": ""},
    {"kind": "setfit_asym", "tag": "setfit_asym_scincl", "model": "malteos/scincl",
     "lr": 2.0e-5, "epochs": 1, "pairs_per_row": 16, "bs": 32, "max_len": 80, "seeds": [52, 152], "full_seeds": [52, 152, 252], "prefix": ""},
    {"kind": "setfit_asym", "tag": "setfit_asym_minilm", "model": "sentence-transformers/all-MiniLM-L6-v2",
     "lr": 2.5e-5, "epochs": 1, "pairs_per_row": 20, "bs": 32, "max_len": 80, "seeds": [62, 162], "full_seeds": [62, 162, 262], "prefix": ""},
    {"kind": "m3_clean", "tag": "m3_clean_specter2", "model": "allenai/specter2_base",
     "lr": 2.5e-5, "epochs": 5, "bs": 32, "max_len": 80, "seeds": [72, 172], "full_seeds": [72, 172, 272], "prefix": ""},
    {"kind": "m3_clean", "tag": "m3_clean_scincl", "model": "malteos/scincl",
     "lr": 2.5e-5, "epochs": 5, "bs": 32, "max_len": 80, "seeds": [82, 182], "full_seeds": [82, 182, 282], "prefix": ""},
]

GPU1_JOBS = [
    {"kind": "setfit_asym", "tag": "setfit_asym_bgel", "model": "BAAI/bge-large-en-v1.5",
     "lr": 1.2e-5, "epochs": 1, "pairs_per_row": 16, "bs": 24, "max_len": 80, "seeds": [92, 192], "full_seeds": [92, 192, 292], "prefix": ""},
    {"kind": "setfit_asym", "tag": "setfit_asym_e5l", "model": "intfloat/e5-large-v2",
     "lr": 1.2e-5, "epochs": 1, "pairs_per_row": 16, "bs": 24, "max_len": 80, "seeds": [102, 202], "full_seeds": [102, 202, 302], "prefix": "query: "},
    {"kind": "m3_clean", "tag": "m3_clean_bgel", "model": "BAAI/bge-large-en-v1.5",
     "lr": 1.5e-5, "epochs": 5, "bs": 32, "max_len": 80, "seeds": [112, 212], "full_seeds": [112, 212, 312], "prefix": ""},
    {"kind": "m3_clean", "tag": "m3_clean_e5l", "model": "intfloat/e5-large-v2",
     "lr": 1.5e-5, "epochs": 5, "bs": 32, "max_len": 80, "seeds": [122, 222], "full_seeds": [122, 222, 322], "prefix": "query: "},
]


def extract_pure_title_sota_embs():
    import numpy as np
    import pandas as pd
    import torch
    from sentence_transformers import SentenceTransformer

    data_dir = find_data_dir()
    tr = pd.read_csv(data_dir / "train_boost.csv", keep_default_na=False)
    te = pd.read_csv(data_dir / "test_boost.csv", keep_default_na=False)
    df = pd.concat([tr[["id", "title"]], te[["id", "title"]]], ignore_index=True)
    df["id_num"] = df["id"].astype(int)
    df = df.sort_values("id_num").reset_index(drop=True)
    np.save(OUT / "emb_ids.npy", df["id"].astype(int).values)
    titles = df["title"].str.rstrip(".").tolist()

    specs = [
        ("bgem3", "BAAI/bge-m3", "", False),
        ("mxbai", "mixedbread-ai/mxbai-embed-large-v1", "", False),
        ("qwen3e8", "Qwen/Qwen3-Embedding-8B", "Instruct: Identify the research topic of this computer science paper title\nQuery: ", True),
    ]
    for tag, model_name, prefix, is_8b in specs:
        t0 = time.time()
        try:
            if is_8b:
                from transformers import BitsAndBytesConfig
                qcfg = BitsAndBytesConfig(load_in_8bit=True)
                m = SentenceTransformer(
                    model_name, device="cuda", trust_remote_code=True,
                    model_kwargs={"quantization_config": qcfg, "device_map": {"": 0}},
                )
                bs = 16
            else:
                m = SentenceTransformer(model_name, device="cuda", trust_remote_code=True)
                bs = 32
            X = m.encode([prefix + t for t in titles], batch_size=bs, normalize_embeddings=True, show_progress_bar=False)
            np.save(OUT / f"{tag}__title.npy", X.astype(np.float32))
            print(f"[emb_w2] saved {tag}__title.npy {X.shape} ({time.time() - t0:.1f}s)", flush=True)
            del m
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"[emb_w2] FAILED {tag}: {repr(e)[:350]}", flush=True)


def format_clean_texts(df, prefix: str = "") -> list[str]:
    out = []
    for r in df.itertuples():
        sv = str(getattr(r, "sub_venue_label", "") or str(r.venue).upper())
        out.append(f"{prefix}{sv} ({r.year}): {r.title}")
    return out


def run_worker(jobs: list[dict], worker_name: str, do_frozen: bool = False):
    if do_frozen:
        extract_pure_title_sota_embs()

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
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

    # --- Helper: Mean-pooled bi-encoder ---
    class BiEncoder(nn.Module):
        def __init__(self, model_name: str):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(model_name)

        def forward(self, input_ids, attention_mask):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            return F.normalize(pooled.float(), p=2, dim=-1)

    def build_asym_pairs(y_int, vids, gids, pairs_per_row: int, seed: int):
        rng = np.random.default_rng(seed)
        n = len(y_int)
        left, right, target = [], [], []
        n_wv = int(round(0.60 * pairs_per_row))
        n_gl = pairs_per_row - n_wv
        for i in range(n):
            yi, vi, gi = y_int[i], vids[i], gids[i]
            elig = np.flatnonzero(gids != gi)
            elig_wv = elig[vids[elig] == vi]

            def sample_from(pool, count):
                if len(pool) == 0 or count <= 0:
                    return
                cross = pool[(y_int[pool] > 1) != (yi > 1)]
                same = pool[(y_int[pool] > 1) == (yi > 1)]
                n_c = count // 2
                n_s = count - n_c
                chosen = []
                if len(cross) > 0 and n_c > 0:
                    chosen.extend(rng.choice(cross, size=n_c, replace=True).tolist())
                if len(same) > 0 and n_s > 0:
                    chosen.extend(rng.choice(same, size=n_s, replace=True).tolist())
                for j in chosen:
                    yj = y_int[j]
                    if (yi == 1) != (yj == 1):
                        t = 0.0
                    elif yi == 1 and yj == 1:
                        t = 0.75
                    else:
                        t = max(0.50, 1.0 - 0.12 * abs(int(yi) - int(yj)))
                    left.append(i); right.append(int(j)); target.append(float(t))

            sample_from(elig_wv if len(elig_wv) >= 4 else elig, n_wv)
            sample_from(elig, n_gl)
        return np.array(left), np.array(right), np.array(target, dtype=np.float32)

    @torch.no_grad()
    def encode_all(model, tok, texts, max_len=80, bs=64):
        model.eval()
        vecs = []
        for s in range(0, len(texts), bs):
            enc = tok(texts[s:s + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            enc = {k: v.to(dev_str) for k, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                v = model(enc["input_ids"], enc["attention_mask"])
            vecs.append(v.float().cpu().numpy())
        return np.vstack(vecs)

    def fit_setfit_asym(cfg, tr_texts, tr_y, tr_v, tr_g, pred_text_lists, seed: int):
        torch.manual_seed(seed); np.random.seed(seed)
        tok = AutoTokenizer.from_pretrained(cfg["model"])
        model = BiEncoder(cfg["model"]).to(dev_str)
        left, right, target = build_asym_pairs(tr_y, tr_v, tr_g, cfg["pairs_per_row"], seed)
        ix = np.arange(len(left))

        def collate(b):
            e1 = tok([tr_texts[left[k]] for k in b], padding=True, truncation=True, max_length=cfg["max_len"], return_tensors="pt")
            e2 = tok([tr_texts[right[k]] for k in b], padding=True, truncation=True, max_length=cfg["max_len"], return_tensors="pt")
            t = torch.tensor(target[b], dtype=torch.float32)
            return e1, e2, t

        dl = DataLoader(ix, batch_size=cfg["bs"], shuffle=True, collate_fn=collate)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
        steps = len(dl) * cfg["epochs"]
        sch = get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)
        scaler = torch.amp.GradScaler("cuda")

        for _ in range(cfg["epochs"]):
            model.train()
            for e1, e2, t in dl:
                e1 = {k: v.to(dev_str) for k, v in e1.items()}
                e2 = {k: v.to(dev_str) for k, v in e2.items()}
                t = t.to(dev_str)
                with torch.autocast("cuda", dtype=torch.float16):
                    v1 = model(e1["input_ids"], e1["attention_mask"])
                    v2 = model(e2["input_ids"], e2["attention_mask"])
                cos = (v1.float() * v2.float()).sum(dim=-1)
                loss = F.mse_loss(cos, t)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sch.step()

        Xtr = encode_all(model, tok, tr_texts, max_len=cfg["max_len"])
        clf = LogisticRegression(C=1.5, max_iter=1000).fit(Xtr, tr_y)
        classes = clf.classes_.astype(np.float64)
        idx1 = list(clf.classes_).index(1)
        preds = []
        for texts in pred_text_lists:
            Xq = encode_all(model, tok, texts, max_len=cfg["max_len"])
            pr = clf.predict_proba(Xq)
            preds.append((pr @ ((classes - 1.0) / 4.0), 1.0 - pr[:, idx1]))
        del model, opt, sch, scaler
        torch.cuda.empty_cache()
        return preds

    # --- 1-Stage MetricAlignedEncoder (Clean Split-SubVenue, NO binary_only) ---
    class MetricAlignedEncoder(nn.Module):
        def __init__(self, model_name: str):
            super().__init__()
            self.cfg = AutoConfig.from_pretrained(model_name)
            self.encoder = AutoModel.from_pretrained(model_name)
            self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
            self.head = nn.Linear(self.cfg.hidden_size, 5)

        def forward(self, input_ids, attention_mask):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            logits = sum(self.head(dp(pooled)) for dp in self.dropouts) / len(self.dropouts)
            return logits.float(), F.normalize(pooled.float(), p=2, dim=-1)

    def build_llrd_opt(model, base_lr: float, llrd: float = 0.92):
        head_p = list(model.head.parameters())
        h_ids = {id(p) for p in head_p}
        layers = {}
        for name, p in model.encoder.named_parameters():
            if not p.requires_grad or id(p) in h_ids:
                continue
            d = 0
            for part in name.split("."):
                if part.isdigit():
                    d = int(part) + 1
                    break
            layers.setdefault(d, []).append(p)
        md = max(layers.keys()) if layers else 0
        groups = [{"params": head_p, "lr": base_lr * 3.0, "weight_decay": 0.01}]
        for d, ps in sorted(layers.items()):
            groups.append({"params": ps, "lr": base_lr * (llrd ** (md - d)), "weight_decay": 0.01})
        return torch.optim.AdamW(groups)

    def m3_loss(logits, emb, y_int, v_id, g_id):
        B = y_int.size(0)
        y_bin = (y_int > 1).float()
        loss_ce = F.cross_entropy(logits, y_int - 1, label_smoothing=0.05)
        probs = F.softmax(logits, dim=-1)
        c_pred = torch.flip(torch.cumsum(torch.flip(probs[:, 1:], dims=[1]), dim=1), dims=[1]).clamp(1e-6, 1.0 - 1e-6)
        thresholds = torch.tensor([1, 2, 3, 4], device=logits.device).unsqueeze(0)
        c_true = (y_int.unsqueeze(1) > thresholds).float()
        loss_ord = -(c_true * torch.log(c_pred) + (1.0 - c_true) * torch.log(1.0 - c_pred)).mean()
        p_good = (1.0 - probs[:, 0]).clamp(1e-6, 1.0 - 1e-6)
        loss_bin = -(y_bin * torch.log(p_good) + (1.0 - y_bin) * torch.log(1.0 - p_good)).mean()

        gain_w = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=logits.device)
        s = (probs * gain_w.unsqueeze(0)).sum(-1) + 0.35 * p_good
        eye = torch.eye(B, dtype=torch.bool, device=logits.device)
        loss_softh = torch.tensor(0.0, device=logits.device)
        if B >= 8 and y_bin.sum() > 0:
            tau = torch.quantile(s.detach(), 0.40)
            m = torch.sigmoid((s - tau) / 0.06)
            r_hat = 1.0 + (m.unsqueeze(0) * torch.sigmoid((s.unsqueeze(0) - s.unsqueeze(1)) / 0.06) * (~eye).float()).sum(1)
            w_hat = 1.0 / torch.log2(r_hat + 1.0)
            q_hat = (m * w_hat * ((y_int.float() - 1.0) / 4.0)).sum() / (m * w_hat).sum().clamp(min=1e-6)
            r_cov = (m * y_bin).sum() / y_bin.sum().clamp(min=1.0)
            loss_softh = 1.0 - 2.0 * q_hat * r_cov / (q_hat + r_cov + 1e-6)

        sim = emb @ emb.T
        pm = (g_id.unsqueeze(0) != g_id.unsqueeze(1)) & (~eye)
        sv = (v_id.unsqueeze(0) == v_id.unsqueeze(1))
        hv = sv & ((v_id.unsqueeze(0) == kr_id) | (v_id.unsqueeze(0) == lics_id))
        pw = torch.where(hv, torch.full_like(sim, 3.0), torch.where(sv, torch.full_like(sim, 2.5), torch.ones_like(sim)))
        bg = (y_int.unsqueeze(0) > 1) & (y_int.unsqueeze(1) > 1)
        bb = (y_int.unsqueeze(0) == 1) & (y_int.unsqueeze(1) == 1)
        cb = ~(bg | bb)
        tg = (1.0 - 0.12 * (y_int.unsqueeze(0) - y_int.unsqueeze(1)).abs().float()).clamp(min=0.50)
        tsim = torch.where(cb, torch.zeros_like(sim), torch.where(bb, torch.full_like(sim, 0.75), tg))
        loss_con = ((sim - tsim).pow(2) * pw * pm.float()).sum() / (pw * pm.float()).sum().clamp(min=1.0)
        return 0.5 * loss_ce + 1.0 * loss_ord + 1.0 * loss_bin + 0.5 * loss_softh + 0.5 * loss_con

    def fit_m3_clean(cfg, tr_texts, tr_y, tr_v, tr_g, pred_text_lists, seed: int):
        torch.manual_seed(seed); np.random.seed(seed)
        tok = AutoTokenizer.from_pretrained(cfg["model"])
        model = MetricAlignedEncoder(cfg["model"]).to(dev_str)
        ix = np.arange(len(tr_texts))

        def collate(b):
            enc = tok([tr_texts[i] for i in b], padding=True, truncation=True, max_length=cfg["max_len"], return_tensors="pt")
            enc["y"] = torch.tensor(tr_y[b], dtype=torch.long)
            enc["v"] = torch.tensor(tr_v[b], dtype=torch.long)
            enc["g"] = torch.tensor(tr_g[b], dtype=torch.long)
            return enc

        dl = DataLoader(ix, batch_size=cfg["bs"], shuffle=True, collate_fn=collate)
        opt = build_llrd_opt(model, cfg["lr"])
        steps = len(dl) * cfg["epochs"]
        sch = get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)
        scaler = torch.amp.GradScaler("cuda")

        for _ in range(cfg["epochs"]):
            model.train()
            for batch in dl:
                yy, vv, gg = batch.pop("y").to(dev_str), batch.pop("v").to(dev_str), batch.pop("g").to(dev_str)
                batch = {k: v.to(dev_str) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=torch.float16):
                    logits, emb = model(batch["input_ids"], batch["attention_mask"])
                loss = m3_loss(logits.float(), emb.float(), yy, vv, gg)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sch.step()

        model.eval()
        w_gain = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        preds = []
        with torch.no_grad():
            for texts in pred_text_lists:
                og, op = [], []
                for s in range(0, len(texts), 64):
                    enc = tok(texts[s:s + 64], padding=True, truncation=True, max_length=cfg["max_len"], return_tensors="pt")
                    enc = {k: v.to(dev_str) for k, v in enc.items()}
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits, _ = model(enc["input_ids"], enc["attention_mask"])
                    pr = F.softmax(logits.float(), dim=-1).cpu().numpy()
                    og.append(pr @ w_gain)
                    op.append(1.0 - pr[:, 0])
                preds.append((np.concatenate(og), np.concatenate(op)))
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
        tr_texts = format_clean_texts(train, cfg["prefix"])
        te_texts = format_clean_texts(test, cfg["prefix"])
        oof_g = np.full(len(train), np.nan)
        oof_p = np.full(len(train), np.nan)
        te_bag_g = np.zeros(len(test))
        te_bag_p = np.zeros(len(test))
        te_full_g = np.zeros(len(test))
        te_full_p = np.zeros(len(test))
        fit_fn = fit_setfit_asym if cfg["kind"] == "setfit_asym" else fit_m3_clean

        try:
            for s_idx, stage in enumerate(("dev0", "dev1", "dev2", "dev3", "confirmation")):
                ts = time.time()
                tr_m = ((st_arr != "confirmation") if stage == "confirmation" else ((st_arr != stage) & (st_arr != "confirmation"))) & non_iclp
                va_m = (st_arr == stage) & non_iclp
                tr_idx, va_idx = np.flatnonzero(tr_m), np.flatnonzero(va_m)
                assert not (set(train["group"].values[tr_idx]) & set(train["group"].values[va_idx]))
                vg_acc, vp_acc = np.zeros(len(va_idx)), np.zeros(len(va_idx))
                for sd in cfg["seeds"]:
                    (vg, vp), (tg, tp) = fit_fn(
                        cfg, [tr_texts[i] for i in tr_idx], y_all[tr_idx], train_v_id[tr_idx], train_g_id[tr_idx],
                        [[tr_texts[i] for i in va_idx], te_texts], seed=sd + s_idx,
                    )
                    vg_acc += vg / len(cfg["seeds"]); vp_acc += vp / len(cfg["seeds"])
                    te_bag_g += tg / (5.0 * len(cfg["seeds"])); te_bag_p += tp / (5.0 * len(cfg["seeds"]))
                oof_g[va_idx] = vg_acc; oof_p[va_idx] = vp_acc
                auc = roc_auc_score((y_all[va_idx] > 1).astype(int), vp_acc)
                rho = spearmanr(vg_acc, y_all[va_idx]).statistic
                print(f"[{worker_name}] {tag} {stage}: AUC={auc:.4f} rho={rho:.4f} ({time.time() - ts:.0f}s)", flush=True)

            full_idx = np.flatnonzero(non_iclp)
            for sd in cfg["full_seeds"]:
                ts = time.time()
                (tg, tp), = fit_fn(
                    cfg, [tr_texts[i] for i in full_idx], y_all[full_idx], train_v_id[full_idx], train_g_id[full_idx],
                    [te_texts], seed=sd,
                )
                te_full_g += tg / len(cfg["full_seeds"]); te_full_p += tp / len(cfg["full_seeds"])
                print(f"[{worker_name}] {tag} full(seed={sd}): done ({time.time() - ts:.0f}s)", flush=True)

            valid_ix = np.flatnonzero(non_iclp)
            oof_df = pd.DataFrame({
                "id": train["id"].values[valid_ix], "stage": train["handoff_stage"].values[valid_ix],
                "pred_gain": oof_g[valid_ix], "pred_pgood": oof_p[valid_ix],
            })
            oof_df.to_csv(OUT / f"oof_{tag}.csv", index=False)
            te_df = pd.DataFrame({
                "id": test["id"].values,
                "pred_gain_full": te_full_g, "pred_pgood_full": te_full_p,
                "pred_gain_bag": te_bag_g, "pred_pgood_bag": te_bag_p,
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
        w = sys.argv[1]
        run_worker(GPU0_JOBS if w == "gpu0" else GPU1_JOBS, w, do_frozen=(w == "gpu0"))
    else:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes", "accelerate"], check=False)
        env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "TOKENIZERS_PARALLELISM": "false"}
        env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "TOKENIZERS_PARALLELISM": "false"}
        p0 = subprocess.Popen([sys.executable, __file__, "gpu0"], env=env0)
        p1 = subprocess.Popen([sys.executable, __file__, "gpu1"], env=env1)
        rc0, rc1 = p0.wait(), p1.wait()
        print(f"Wave 2 Enc finished rc0={rc0}, rc1={rc1}", flush=True)
        if rc0 != 0 and rc1 != 0:
            sys.exit(1)
