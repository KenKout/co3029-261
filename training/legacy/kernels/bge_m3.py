"""RTX Pro 6000 (96 GB Blackwell, native bf16, 100% offline): Wave 3 High-Diversity Fast Trio (~15 min).

3 completely orthogonal architectures not in Wave 1/2:
  1. bge_m3_clean_m3_bf16        : Full end-to-end MetricAlignedEncoder fine-tune of BGE-M3 (568M, 2 seeds/stage, 3 seeds full)
  2. qwen3_reranker_8b_clean_bf16: Relevance-pretrained Qwen3-Reranker-8B native bf16 Pure PyTorch LoRA
  3. phi4_14b_clean_bf16         : Microsoft Phi-4 14B STEM/CS reasoning model native bf16 Pure PyTorch LoRA (qkv_proj/gate_up_proj aware!)

Strict leak-free Handoff 6 stages (dev0..3 without confirmation, confirmation, 3-seed full refit) + immutability checks.
"""
from __future__ import annotations

import gc
import glob
import json
import math
import os
import subprocess
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
OUT = Path("/kaggle/working")

TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "qkv_proj", "gate_up_proj",
)


def find_data_dir() -> Path:
    matches = glob.glob("/kaggle/input/**/train_boost.csv", recursive=True)
    if not matches:
        raise FileNotFoundError("Could not find train_boost.csv under /kaggle/input")
    return Path(matches[0]).parent


def find_model_dirs() -> list[Path]:
    return sorted({Path(p).parent for p in glob.glob("/kaggle/input/**/config.json", recursive=True)})


def resolve_model_dir_optional(model_dirs: list[Path], hints: list[str]) -> Path | None:
    for h in hints:
        hl = h.lower()
        for d in model_dirs:
            if hl in str(d).lower():
                return d
    return None


def format_enc_text(row) -> str:
    sv = str(getattr(row, "sub_venue_label", "") or str(row.venue).upper())
    return f"{sv} ({row.year}) | {row.title}"


def format_llm_prompt(row) -> str:
    authors = str(row.authors)[:120] if str(row.authors) else "Unknown"
    sv_label = str(getattr(row, "sub_venue_label", "") or str(row.venue).upper())
    return (
        "Rate this computer science researcher's reading priority from 1 (skip) to 5 (must read).\n"
        f"Venue: {sv_label} ({row.year})\n"
        f"Title: {row.title}\n"
        f"Authors: {authors}\n"
        "Rating (1-5): "
    )


def main():
    print("=== Hardware Check (RTX Pro 6000 Wave 3) ===", flush=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], check=False)

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import transformers
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    from torch.utils.data import DataLoader
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    use_bf16 = torch.cuda.is_bf16_supported()
    print(f"PyTorch={torch.__version__} transformers={transformers.__version__} GPU={torch.cuda.get_device_name(0)} VRAM={vram_gb:.1f}GB bf16={use_bf16}", flush=True)
    assert vram_gb >= 40.0, f"Expected RTX Pro 6000 (>=40GB), got {vram_gb:.1f}GB"
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    dev_str = "cuda"

    data_dir = find_data_dir()
    model_dirs = find_model_dirs()
    print(f"Mounted model dirs ({len(model_dirs)}): {[str(d) for d in model_dirs]}", flush=True)

    train = pd.read_csv(data_dir / "train_boost.csv", keep_default_na=False)
    test = pd.read_csv(data_dir / "test_boost.csv", keep_default_na=False)
    train["Label"] = train["Label"].astype(int)
    non_iclp = (train["venue"].values != "iclp")
    st_arr = train["handoff_stage"].values
    y_all = train["Label"].values
    w_gain = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    w_gain_t = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], device=dev_str, dtype=torch.float32)
    thresholds_t = torch.tensor([1, 2, 3, 4], device=dev_str).unsqueeze(0)

    log = []

    # ------------------------------------------------------------------
    # PART 1: Full End-to-End MetricAlignedEncoder on BGE-M3 (bf16!)
    # ------------------------------------------------------------------
    bge_dir = resolve_model_dir_optional(model_dirs, ["bge-m3", "m3"])
    if bge_dir is not None:
        t0 = time.time()
        tag = "bge_m3_clean_m3_bf16"
        try:
            print(f"\n[w3] === START {tag} from {bge_dir} ===", flush=True)
            tok = AutoTokenizer.from_pretrained(str(bge_dir), local_files_only=True, trust_remote_code=True)
            tr_enc_texts = [format_enc_text(r) for r in train.itertuples()]
            te_enc_texts = [format_enc_text(r) for r in test.itertuples()]
            tr_venues = train["venue"].values

            class MetricAlignedEncoder(nn.Module):
                def __init__(self, mdir: str):
                    super().__init__()
                    self.enc = AutoModel.from_pretrained(mdir, local_files_only=True, trust_remote_code=True)
                    h = self.enc.config.hidden_size
                    self.norm = nn.LayerNorm(h)
                    self.drops = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
                    self.head = nn.Linear(h, 5)

                def forward(self, input_ids, attention_mask):
                    out = self.enc(input_ids=input_ids, attention_mask=attention_mask)
                    mask = attention_mask.unsqueeze(-1).float()
                    pooled = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                    h = self.norm(pooled)
                    logits = sum(self.head(d(h)) for d in self.drops) / len(self.drops)
                    return logits, F.normalize(h, p=2, dim=-1)

            def enc_loss(logits, emb, y_int, v_int):
                loss_ce = F.cross_entropy(logits, y_int - 1, label_smoothing=0.06)
                probs = F.softmax(logits, dim=-1)
                c_pred = torch.flip(torch.cumsum(torch.flip(probs[:, 1:], dims=[1]), dim=1), dims=[1]).clamp(1e-6, 1.0 - 1e-6)
                c_true = (y_int.unsqueeze(1) > thresholds_t).float()
                loss_ord = -(c_true * torch.log(c_pred) + (1.0 - c_true) * torch.log(1.0 - c_pred)).mean()
                p_good = (1.0 - probs[:, 0]).clamp(1e-6, 1.0 - 1e-6)
                y_bin = (y_int > 1).float()
                loss_bin = -(y_bin * torch.log(p_good) + (1.0 - y_bin) * torch.log(1.0 - p_good)).mean()
                g_pred = (probs * w_gain_t).sum(dim=-1)
                g_true = (y_int.float() - 1.0) / 4.0
                dg_true = g_true.unsqueeze(1) - g_true.unsqueeze(0)
                pm = dg_true > 1e-4
                loss_rk = (dg_true[pm] * F.softplus(-6.0 * (g_pred.unsqueeze(1) - g_pred.unsqueeze(0))[pm])).mean() if pm.any() else torch.tensor(0.0, device=logits.device)
                # Within-venue supervised contrastive aux
                same_v = (v_int.unsqueeze(1) == v_int.unsqueeze(0)) & (~torch.eye(len(v_int), dtype=torch.bool, device=logits.device))
                sim = emb @ emb.T
                same_bin = (y_bin.unsqueeze(1) == y_bin.unsqueeze(0))
                pos_c = same_v & same_bin
                neg_c = same_v & (~same_bin)
                loss_con = (F.relu(0.75 - sim[pos_c]).mean() if pos_c.any() else 0.0) + (F.relu(sim[neg_c] - 0.25).mean() if neg_c.any() else 0.0)
                return 0.5 * loss_ce + 1.0 * loss_ord + 1.0 * loss_bin + 0.25 * loss_rk + 0.15 * loss_con

            v_map = {v: i for i, v in enumerate(sorted(set(tr_venues)))}
            tr_vint = np.array([v_map[v] for v in tr_venues], dtype=np.int64)

            def fit_enc_seed(tr_idx, pred_lists, seed: int):
                torch.manual_seed(seed); np.random.seed(seed)
                mdl = MetricAlignedEncoder(str(bge_dir)).to(dev_str)
                # Layer-wise LR decay (head 4e-4, top encoder 2.5e-5, lower 1.2e-5)
                head_p = list(mdl.head.parameters()) + list(mdl.norm.parameters())
                enc_p = list(mdl.enc.parameters())
                opt = torch.optim.AdamW([{"params": enc_p, "lr": 1.8e-5}, {"params": head_p, "lr": 3.0e-4}], weight_decay=0.01)
                ix = np.arange(len(tr_idx))
                def collate_tr(bix):
                    sel = tr_idx[bix]
                    enc = tok([tr_enc_texts[i] for i in sel], padding=True, truncation=True, max_length=96, return_tensors="pt")
                    enc["y"] = torch.tensor(y_all[sel], dtype=torch.long)
                    enc["v"] = torch.tensor(tr_vint[sel], dtype=torch.long)
                    return enc
                dl = DataLoader(ix, batch_size=32, shuffle=True, collate_fn=collate_tr)
                steps = len(dl) * 5
                sch = get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)
                for _ in range(5):
                    mdl.train()
                    for batch in dl:
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=compute_dtype):
                            logits, emb = mdl(batch["input_ids"].to(dev_str), batch["attention_mask"].to(dev_str))
                        loss = enc_loss(logits.float(), emb.float(), batch["y"].to(dev_str), batch["v"].to(dev_str))
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                        opt.step(); sch.step()
                mdl.eval()
                outs = []
                with torch.no_grad():
                    for tlist in pred_lists:
                        ps = []
                        for s0 in range(0, len(tlist), 64):
                            enc = tok(tlist[s0:s0+64], padding=True, truncation=True, max_length=96, return_tensors="pt")
                            with torch.autocast("cuda", dtype=compute_dtype):
                                logits, _ = mdl(enc["input_ids"].to(dev_str), enc["attention_mask"].to(dev_str))
                            ps.append(F.softmax(logits.float(), dim=-1).cpu().numpy())
                        outs.append(np.vstack(ps))
                del mdl, opt, sch
                gc.collect(); torch.cuda.empty_cache()
                return outs

            oof_p = np.full((len(train), 5), np.nan, dtype=np.float64)
            te_bag = np.zeros((len(test), 5), dtype=np.float64)
            te_full = np.zeros((len(test), 5), dtype=np.float64)
            for s_idx, stage in enumerate(("dev0", "dev1", "dev2", "dev3", "confirmation")):
                ts = time.time()
                tr_m = ((st_arr != "confirmation") if stage == "confirmation" else ((st_arr != stage) & (st_arr != "confirmation"))) & non_iclp
                va_m = (st_arr == stage) & non_iclp
                tr_idx, va_idx = np.flatnonzero(tr_m), np.flatnonzero(va_m)
                assert not (set(train["group"].values[tr_idx]) & set(train["group"].values[va_idx]))
                vp_acc = np.zeros((len(va_idx), 5)); tp_acc = np.zeros((len(test), 5))
                for sd in (42 + s_idx, 142 + s_idx):
                    vp, tp = fit_enc_seed(tr_idx, [[tr_enc_texts[i] for i in va_idx], te_enc_texts], seed=sd)
                    vp_acc += vp / 2.0; tp_acc += tp / 2.0
                oof_p[va_idx] = vp_acc; te_bag += tp_acc / 5.0
                auc = roc_auc_score((y_all[va_idx] > 1).astype(int), 1.0 - vp_acc[:, 0])
                rho = spearmanr(vp_acc @ w_gain, y_all[va_idx]).statistic
                print(f"[w3] {tag} {stage:12s}: AUC={auc:.4f} rho={rho:.4f} ({time.time()-ts:.0f}s)", flush=True)

            full_idx = np.flatnonzero(non_iclp)
            for sd in (42, 142, 242):
                (tp,) = fit_enc_seed(full_idx, [te_enc_texts], seed=sd)
                te_full += tp / 3.0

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
            conf_m = oof_df["stage"].values == "confirmation"
            y_conf = y_all[valid_ix][conf_m]
            entry = {
                "tag": tag, "model_dir": str(bge_dir),
                "dev_auc": float(roc_auc_score((y_dev > 1).astype(int), oof_df["pred_pgood"].values[dev_m])),
                "dev_spearman": float(spearmanr(oof_df["pred_gain"].values[dev_m], y_dev).statistic),
                "conf_auc": float(roc_auc_score((y_conf > 1).astype(int), oof_df["pred_pgood"].values[conf_m])),
                "conf_spearman": float(spearmanr(oof_df["pred_gain"].values[conf_m], y_conf).statistic),
                "seconds": float(time.time() - t0),
            }
            log.append(entry)
            print(f"[w3] SAVED {tag}: {entry}", flush=True)
            (OUT / "log_rtx6000_w3.json").write_text(json.dumps(log, indent=2))
        except Exception as e:
            import traceback
            print(f"[w3] FAILED {tag}: {e}\n{traceback.format_exc()}", flush=True)
            log.append({"tag": tag, "error": repr(e)[:400]})
            (OUT / "log_rtx6000_w3.json").write_text(json.dumps(log, indent=2))

    # ------------------------------------------------------------------
    # PART 2: Pure PyTorch bf16 LoRA for Qwen3-Reranker-8B & Phi-4 14B!
    # ------------------------------------------------------------------
    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.05):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            self.scaling = float(alpha) / float(r)
            self.drop = nn.Dropout(dropout)
            dev = base.weight.device
            self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
            self.reset_adapter()

        def reset_adapter(self):
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            lx = F.linear(F.linear(self.drop(x).float(), self.lora_A), self.lora_B) * self.scaling
            return out + lx.to(out.dtype)

    def inject_lora(model, r=16, alpha=32, dropout=0.05):
        for p in model.parameters():
            p.requires_grad = False
        adapters = []
        for _, parent in list(model.named_modules()):
            for child_name, child in list(parent.named_children()):
                if child_name in TARGET_MODULES and isinstance(child, nn.Linear):
                    w = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
                    setattr(parent, child_name, w)
                    adapters.append(w)
        return adapters

    def reset_lora(adapters, seed: int):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        for ad in adapters:
            ad.reset_adapter()

    def base_cksum(adapters) -> float:
        return sum(float(ad.base.weight.float().sum().item()) for ad in (adapters[0], adapters[len(adapters)//2], adapters[-1]))

    def get_digit_ids(tok) -> list[int]:
        ids = []
        for d in ("1", "2", "3", "4", "5"):
            enc = tok.encode(d, add_special_tokens=False)
            tid = enc[-1]
            if tok.decode([tid]).strip() != d:
                enc = tok.encode(f" {d}", add_special_tokens=False)
                tid = enc[-1]
            assert tok.decode([tid]).strip() == d, f"Digit {d} decoded as {tok.decode([tid])!r}"
            ids.append(tid)
        return ids

    def llm_loss(logits_5: torch.Tensor, y_int: torch.Tensor) -> torch.Tensor:
        loss_ce = F.cross_entropy(logits_5, y_int - 1, label_smoothing=0.06)
        probs = F.softmax(logits_5, dim=-1)
        c_pred = torch.flip(torch.cumsum(torch.flip(probs[:, 1:], dims=[1]), dim=1), dims=[1]).clamp(1e-6, 1.0 - 1e-6)
        c_true = (y_int.unsqueeze(1) > thresholds_t).float()
        loss_ord = -(c_true * torch.log(c_pred) + (1.0 - c_true) * torch.log(1.0 - c_pred)).mean()
        p_good = (1.0 - probs[:, 0]).clamp(1e-6, 1.0 - 1e-6)
        y_bin = (y_int > 1).float()
        loss_bin = -(y_bin * torch.log(p_good) + (1.0 - y_bin) * torch.log(1.0 - p_good)).mean()
        g_pred = (probs * w_gain_t).sum(dim=-1)
        g_true = (y_int.float() - 1.0) / 4.0
        dg_true = g_true.unsqueeze(1) - g_true.unsqueeze(0)
        pm = dg_true > 1e-4
        loss_rk = (dg_true[pm] * F.softplus(-6.0 * (g_pred.unsqueeze(1) - g_pred.unsqueeze(0))[pm])).mean() if pm.any() else torch.tensor(0.0, device=logits_5.device)
        return 0.5 * loss_ce + 1.0 * loss_ord + 1.0 * loss_bin + 0.25 * loss_rk

    tr_prompts = [format_llm_prompt(r) for r in train.itertuples()]
    te_prompts = [format_llm_prompt(r) for r in test.itertuples()]

    llm_jobs = [
        {"tag": "qwen3_reranker_8b_clean_bf16", "hints": ["qwen-3-reranker", "reranker"], "lr": 1.0e-4, "epochs": 3, "bs": 16, "seed": 701, "full_seeds": [701, 801, 901]},
        {"tag": "phi4_14b_clean_bf16", "hints": ["phi-4", "phi4"], "lr": 1.0e-4, "epochs": 3, "bs": 16, "seed": 702, "full_seeds": [702, 802, 902]},
    ]

    for cfg in llm_jobs:
        mdir = resolve_model_dir_optional(model_dirs, cfg["hints"])
        if mdir is None:
            print(f"[w3] Skipping {cfg['tag']} (not mounted)", flush=True)
            continue
        t0 = time.time()
        tag = cfg["tag"]
        model = None
        try:
            print(f"\n[w3] === LOADING {tag} from {mdir} ===", flush=True)
            tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True, trust_remote_code=True)
            tok.padding_side = "right"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            digit_ids_t = torch.tensor(get_digit_ids(tok), dtype=torch.long, device=dev_str)
            model = AutoModelForCausalLM.from_pretrained(
                str(mdir), torch_dtype=compute_dtype, low_cpu_mem_usage=True,
                device_map={"": 0}, local_files_only=True, trust_remote_code=True,
            )
            model.config.use_cache = False
            model.config.pad_token_id = tok.pad_token_id
            adapters = inject_lora(model, r=16, alpha=32, dropout=0.05)
            assert len(adapters) > 0, f"No LoRA target layers matched for {tag}!"
            init_ck = base_cksum(adapters)
            print(f"[w3] Loaded {tag}: {len(adapters)} LoRA layers, alloc={torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)

            def run_stage(tr_idx, pred_lists, seed: int):
                assert abs(base_cksum(adapters) - init_ck) < 1e-3, "Frozen base weights mutated!"
                reset_lora(adapters, seed); np.random.seed(seed)
                ix = np.arange(len(tr_idx))
                def collate_tr(bix):
                    sel = tr_idx[bix]
                    enc = tok([tr_prompts[i] for i in sel], padding=True, truncation=True, max_length=96, return_tensors="pt")
                    enc["y"] = torch.tensor(y_all[sel], dtype=torch.long)
                    return enc
                dl = DataLoader(ix, batch_size=cfg["bs"], shuffle=True, collate_fn=collate_tr)
                params = [p for p in model.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01)
                steps = len(dl) * cfg["epochs"]
                sch = get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)
                for _ in range(cfg["epochs"]):
                    model.train()
                    for batch in dl:
                        opt.zero_grad(set_to_none=True)
                        inp = batch["input_ids"].to(dev_str); am = batch["attention_mask"].to(dev_str)
                        with torch.autocast("cuda", dtype=compute_dtype):
                            out = model(input_ids=inp, attention_mask=am, use_cache=False)
                            lp = am.sum(dim=1) - 1
                            l5 = out.logits[torch.arange(inp.size(0), device=dev_str), lp][:, digit_ids_t].float()
                        loss = llm_loss(l5, batch["y"].to(dev_str))
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step(); sch.step()
                model.eval()
                outs = []
                with torch.no_grad():
                    for tlist in pred_lists:
                        ps = []
                        for s0 in range(0, len(tlist), 32):
                            enc = tok(tlist[s0:s0+32], padding=True, truncation=True, max_length=96, return_tensors="pt")
                            inp = enc["input_ids"].to(dev_str); am = enc["attention_mask"].to(dev_str)
                            with torch.autocast("cuda", dtype=compute_dtype):
                                out = model(input_ids=inp, attention_mask=am, use_cache=False)
                                lp = am.sum(dim=1) - 1
                                l5 = out.logits[torch.arange(inp.size(0), device=dev_str), lp][:, digit_ids_t].float()
                            ps.append(F.softmax(l5, dim=-1).cpu().numpy())
                        outs.append(np.vstack(ps))
                del opt, sch; torch.cuda.empty_cache()
                return outs

            oof_p = np.full((len(train), 5), np.nan, dtype=np.float64)
            te_bag = np.zeros((len(test), 5), dtype=np.float64)
            te_full = np.zeros((len(test), 5), dtype=np.float64)
            for s_idx, stage in enumerate(("dev0", "dev1", "dev2", "dev3", "confirmation")):
                ts = time.time()
                tr_m = ((st_arr != "confirmation") if stage == "confirmation" else ((st_arr != stage) & (st_arr != "confirmation"))) & non_iclp
                va_m = (st_arr == stage) & non_iclp
                tr_idx, va_idx = np.flatnonzero(tr_m), np.flatnonzero(va_m)
                assert not (set(train["group"].values[tr_idx]) & set(train["group"].values[va_idx]))
                vp, tp = run_stage(tr_idx, [[tr_prompts[i] for i in va_idx], te_prompts], seed=cfg["seed"] + s_idx)
                oof_p[va_idx] = vp; te_bag += tp / 5.0
                auc = roc_auc_score((y_all[va_idx] > 1).astype(int), 1.0 - vp[:, 0])
                rho = spearmanr(vp @ w_gain, y_all[va_idx]).statistic
                print(f"[w3] {tag} {stage:12s}: AUC={auc:.4f} rho={rho:.4f} ({time.time()-ts:.0f}s)", flush=True)

            full_idx = np.flatnonzero(non_iclp)
            for sd in cfg["full_seeds"]:
                (tp,) = run_stage(full_idx, [te_prompts], seed=sd)
                te_full += tp / len(cfg["full_seeds"])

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
            conf_m = oof_df["stage"].values == "confirmation"
            y_conf = y_all[valid_ix][conf_m]
            entry = {
                "tag": tag, "model_dir": str(mdir),
                "dev_auc": float(roc_auc_score((y_dev > 1).astype(int), oof_df["pred_pgood"].values[dev_m])),
                "dev_spearman": float(spearmanr(oof_df["pred_gain"].values[dev_m], y_dev).statistic),
                "conf_auc": float(roc_auc_score((y_conf > 1).astype(int), oof_df["pred_pgood"].values[conf_m])),
                "conf_spearman": float(spearmanr(oof_df["pred_gain"].values[conf_m], y_conf).statistic),
                "seconds": float(time.time() - t0),
            }
            log.append(entry)
            print(f"[w3] SAVED {tag}: {entry}", flush=True)
            (OUT / "log_rtx6000_w3.json").write_text(json.dumps(log, indent=2))
        except Exception as e:
            import traceback
            print(f"[w3] FAILED {tag}: {e}\n{traceback.format_exc()}", flush=True)
            log.append({"tag": tag, "error": repr(e)[:400]})
            (OUT / "log_rtx6000_w3.json").write_text(json.dumps(log, indent=2))
        finally:
            if model is not None:
                del model
            gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
