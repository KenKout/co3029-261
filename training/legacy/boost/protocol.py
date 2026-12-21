"""Track 0: Locked data loading, Handoff 6-stage exact splits, and 5x5 Repeated SGKF."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from freshrec.data import decode, groups as make_groups
from boost.metrics import battleground_mask, evaluate_predictions, h_score, make_priority, test_mix_reweighted_h

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "data" / "assignment-data-mining-261.zip"
HANDOFF_MATRICES = ROOT / "artifacts" / "nestedstack_t4_v1" / "matrices" / "team_nestedstack"
SEED2718_UNITS = ROOT / "artifacts" / "deberta_new_seed_v1" / "remote_results" / "units"
BOOST_DATA = ROOT / "data" / "boost_v1"
HANDOFF_STAGES = ("dev0", "dev1", "dev2", "dev3", "confirmation", "full")
REP_SEEDS = (100, 101, 102, 103, 104)


def load_clean_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Decode train, test (RTF), and sample submission directly from the verified competition ZIP."""
    with zipfile.ZipFile(ARCHIVE) as z:
        entries = {Path(i.filename).name.casefold(): i.filename for i in z.infolist() if not i.is_dir()}
        tr_rows, _ = decode(z.read(entries["train.csv"]), labeled=True)
        te_rows, _ = decode(z.read(entries["test.csv"]), labeled=False)
        sample_df = pd.read_csv(z.open(entries["submission.csv"]))

    all_rows = tr_rows + te_rows
    grps = make_groups(all_rows)
    for r, g in zip(all_rows, grps):
        r["group"] = g

    train_df = pd.DataFrame(tr_rows)
    test_df = pd.DataFrame(te_rows)
    train_df["id"] = train_df["id"].astype(str)
    test_df["id"] = test_df["id"].astype(str)
    sample_df["id"] = sample_df["id"].astype(str)
    train_df["Label"] = train_df["Label"].astype(int)
    train_df["year_int"] = pd.to_numeric(train_df["year"], errors="coerce").fillna(2020).astype(int)
    test_df["year_int"] = pd.to_numeric(test_df["year"], errors="coerce").fillna(2020).astype(int)
    return train_df, test_df, sample_df


def load_handoff_stages() -> dict[str, dict]:
    """Load exact locked Handoff 8-branch matrices & Ridge alpha=50 predictions for all 6 stages."""
    stages = {}
    for st in HANDOFF_STAGES:
        md = np.load(HANDOFF_MATRICES / st / "meta_data.npz", allow_pickle=False)
        mp = np.load(HANDOFF_MATRICES / st / "meta_predictions.npz", allow_pickle=False)
        stages[st] = {
            "columns": md["columns"].astype(str).tolist(),
            "train_ids": md["training_ids"].astype(str),
            "train_X": md["training"].astype(np.float64),
            "query_ids": md["query_ids"].astype(str),
            "query_X": md["query"].astype(np.float64),
            "ridge_a50": mp["ridge_a50"].astype(np.float64),
        }
    return stages


def build_or_load_splits(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Freeze & verify all splits: Handoff exact 5-part, Seed 2718, and 5x5 Repeated SGKF."""
    BOOST_DATA.mkdir(parents=True, exist_ok=True)
    tr_path = BOOST_DATA / "train_splits.csv"
    te_path = BOOST_DATA / "test_clean.csv"
    sa_path = BOOST_DATA / "sample_submission.csv"

    if tr_path.exists() and te_path.exists() and sa_path.exists() and not force:
        tr = pd.read_csv(tr_path, keep_default_na=False)
        te = pd.read_csv(te_path, keep_default_na=False)
        sa = pd.read_csv(sa_path, keep_default_na=False)
        tr["id"] = tr["id"].astype(str)
        te["id"] = te["id"].astype(str)
        sa["id"] = sa["id"].astype(str)
        tr["Label"] = tr["Label"].astype(int)
        tr["year_int"] = tr["year_int"].astype(int)
        te["year_int"] = te["year_int"].astype(int)
        return tr, te, sa

    train_df, test_df, sample_df = load_clean_data()
    stages = load_handoff_stages()

    # 1. Exact Handoff 5-part stage mapping (dev0, dev1, dev2, dev3, confirmation)
    stage_map = {}
    for st in ("dev0", "dev1", "dev2", "dev3", "confirmation"):
        for qid in stages[st]["query_ids"]:
            assert qid not in stage_map, f"Duplicate query id {qid}"
            stage_map[qid] = st
    assert set(stage_map.keys()) == set(train_df["id"]), "Handoff partition does not cover all 2494 rows"
    train_df["handoff_stage"] = train_df["id"].map(stage_map)
    stage_to_fold = {"dev0": 0, "dev1": 1, "dev2": 2, "dev3": 3, "confirmation": 4}
    train_df["handoff_fold5"] = train_df["handoff_stage"].map(stage_to_fold).astype(int)

    # Verify 0 group crossings in Handoff partition
    grp_check = train_df.groupby("group")["handoff_stage"].nunique()
    assert int((grp_check > 1).sum()) == 0, "Group crosses Handoff stages!"

    # 2. Exact Seed 2718 4-fold dev partition (recorded in deberta_new_seed_v1 audits)
    s2718_map = {}
    for f in range(4):
        audit_path = SEED2718_UNITS / str(f) / "outer" / "minilm_all" / "audit.json"
        if audit_path.exists():
            aud = json.loads(audit_path.read_text())
            for qid in aud["query_ids"]:
                s2718_map[str(qid)] = f
    train_df["seed2718_fold"] = train_df["id"].map(lambda i: s2718_map.get(i, -1)).astype(int)

    # 3. 5x5 Repeated StratifiedGroupKFold (25 folds on all 2,494 rows)
    strata = (train_df["venue"] + "_" + train_df["Label"].astype(str)).values
    grps = train_df["group"].values
    for r_idx, seed in enumerate(REP_SEEDS):
        col = f"rep{r_idx}_fold"
        assign = np.full(len(train_df), -1, dtype=int)
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (_, va) in enumerate(cv.split(np.zeros(len(train_df)), strata, grps)):
            assign[va] = fold
        assert (assign >= 0).all()
        train_df[col] = assign
        assert int((train_df.groupby("group")[col].nunique() > 1).sum()) == 0

    train_df.to_csv(tr_path, index=False)
    test_df.to_csv(te_path, index=False)
    sample_df.to_csv(sa_path, index=False)
    return train_df, test_df, sample_df


def handoff_stage_indices(train_df: pd.DataFrame, stage: str, no_iclp: bool = True):
    """Return strictly leak-free (train_idx, val_idx) for a Handoff stage.

    - dev0..dev3: train on the other 3 dev folds ONLY (confirmation NEVER enters!)
    - confirmation: train on all 4 dev folds, evaluate on confirmation
    - full: train on all 2,494 rows, val_idx is empty (evaluate on test)
    """
    st_arr = train_df["handoff_stage"].values
    non_iclp = (train_df["venue"].values != "iclp")
    if stage in ("dev0", "dev1", "dev2", "dev3"):
        tr_m = (st_arr != stage) & (st_arr != "confirmation")
        va_m = (st_arr == stage)
    elif stage == "confirmation":
        tr_m = (st_arr != "confirmation")
        va_m = (st_arr == "confirmation")
    elif stage == "full":
        tr_m = np.ones(len(train_df), dtype=bool)
        va_m = np.zeros(len(train_df), dtype=bool)
    else:
        raise ValueError(f"Unknown stage {stage}")

    if no_iclp:
        tr_m = tr_m & non_iclp

    tr_idx = np.flatnonzero(tr_m)
    va_idx = np.flatnonzero(va_m)

    # Strict group-disjointness assertion
    if len(va_idx) > 0:
        assert not (set(train_df["group"].values[tr_idx]) & set(train_df["group"].values[va_idx]))
    if stage != "full":
        assert not (st_arr[tr_idx] == "confirmation").any()
    return tr_idx, va_idx


def _is_id_ge_713(pid) -> bool:
    s = str(pid).strip()
    return s.isdigit() and int(s) >= 713


def evaluate_handoff_oof(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dev_scores: dict[str, float],
    conf_scores: dict[str, float],
    dev_rank_scores: dict[str, float] | None = None,
    conf_rank_scores: dict[str, float] | None = None,
    keep: float = 0.60,
    ref_dev_scores: dict[str, float] | None = None,
    ref_conf_scores: dict[str, float] | None = None,
) -> dict:
    """Evaluate predictions on Handoff's exact 4 dev folds, confirmation, and combined 5 folds."""
    dev_rank_scores = dev_scores if dev_rank_scores is None else dev_rank_scores
    conf_rank_scores = conf_scores if conf_rank_scores is None else conf_rank_scores

    non_iclp = train_df[train_df["venue"] != "iclp"].copy()
    fold_results = []
    dev_713_folds = []
    all_dev_ids, all_dev_y, all_dev_v, all_dev_yr, all_dev_s, all_dev_r, all_dev_ref = [], [], [], [], [], [], []
    for st in ("dev0", "dev1", "dev2", "dev3"):
        sub = non_iclp[non_iclp["handoff_stage"] == st]
        ids = sub["id"].values
        y = sub["Label"].values
        vs = sub["venue"].values
        yrs = sub["year_int"].values
        s = np.array([dev_scores[i] for i in ids], dtype=np.float64)
        r = np.array([dev_rank_scores[i] for i in ids], dtype=np.float64)
        ref = np.array([ref_dev_scores[i] for i in ids], dtype=np.float64) if ref_dev_scores else s
        bg = battleground_mask(ref)
        res = evaluate_predictions(ids, y, vs, s, r, keep=keep, ref_battleground_mask=bg)
        res["stage"] = st
        fold_results.append(res)
        m713 = np.array([_is_id_ge_713(i) for i in ids], dtype=bool)
        if m713.any():
            dev_713_folds.append(h_score(ids[m713], make_priority(s[m713], keep=keep, rank_scores=r[m713]), y[m713])[0])
        all_dev_ids.append(ids); all_dev_y.append(y); all_dev_v.append(vs); all_dev_yr.append(yrs)
        all_dev_s.append(s); all_dev_r.append(r); all_dev_ref.append(ref)

    # Pooled dev metrics (global AUC, Battleground AUC, Test-mix H)
    d_ids = np.concatenate(all_dev_ids)
    d_y = np.concatenate(all_dev_y)
    d_v = np.concatenate(all_dev_v)
    d_yr = np.concatenate(all_dev_yr)
    d_s = np.concatenate(all_dev_s)
    d_r = np.concatenate(all_dev_r)
    d_ref = np.concatenate(all_dev_ref)
    dev_pooled = evaluate_predictions(d_ids, d_y, d_v, d_s, d_r, keep=keep, ref_battleground_mask=battleground_mask(d_ref))
    dev_tmix = test_mix_reweighted_h(
        d_ids, d_y, d_v, d_yr, d_s, d_r,
        test_venues=test_df["venue"].values, test_years=test_df["year_int"].values, keep=keep
    )

    # Confirmation (405 non-ICLP)
    csub = non_iclp[non_iclp["handoff_stage"] == "confirmation"]
    c_ids = csub["id"].values
    c_y = csub["Label"].values
    c_v = csub["venue"].values
    c_s = np.array([conf_scores[i] for i in c_ids], dtype=np.float64)
    c_r = np.array([conf_rank_scores[i] for i in c_ids], dtype=np.float64)
    c_ref = np.array([ref_conf_scores[i] for i in c_ids], dtype=np.float64) if ref_conf_scores else c_s
    conf_res = evaluate_predictions(c_ids, c_y, c_v, c_s, c_r, keep=keep, ref_battleground_mask=battleground_mask(c_ref))
    cm713 = np.array([_is_id_ge_713(i) for i in c_ids], dtype=bool)
    conf_713_H = float(h_score(c_ids[cm713], make_priority(c_s[cm713], keep=keep, rank_scores=c_r[cm713]), c_y[cm713])[0]) if cm713.any() else float("nan")

    # 5-fold mean (4 dev folds + confirmation)
    all5_H = [fr["H"] for fr in fold_results] + [conf_res["H"]]
    dev_713_H = float(np.mean(dev_713_folds)) if dev_713_folds else float("nan")
    all5_713_H = float(np.mean(dev_713_folds + [conf_713_H])) if (dev_713_folds and np.isfinite(conf_713_H)) else float("nan")
    return {
        "dev_H": float(np.mean([fr["H"] for fr in fold_results])),
        "dev_H_std": float(np.std([fr["H"] for fr in fold_results])),
        "dev_Q": float(np.mean([fr["Q"] for fr in fold_results])),
        "dev_R": float(np.mean([fr["R"] for fr in fold_results])),
        "dev_folds_H": [fr["H"] for fr in fold_results],
        "dev_713_H": dev_713_H,
        "conf_713_H": conf_713_H,
        "all5_713_H": all5_713_H,
        "dev_auc": dev_pooled["auc"],
        "dev_bg_auc": dev_pooled["bg_auc"],
        "dev_spearman": dev_pooled["spearman"],
        "dev_venue_auc": dev_pooled["venue_auc"],
        "dev_test_mix_H": dev_tmix["test_mix_H_mean"],
        "conf_H": conf_res["H"],
        "conf_Q": conf_res["Q"],
        "conf_R": conf_res["R"],
        "conf_auc": conf_res["auc"],
        "conf_bg_auc": conf_res["bg_auc"],
        "conf_spearman": conf_res["spearman"],
        "all5_H": float(np.mean(all5_H)),
        "all5_H_std": float(np.std(all5_H)),
    }


def evaluate_repeated_cv(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rep_scores: np.ndarray,
    rep_rank_scores: np.ndarray | None = None,
    keep: float = 0.60,
    ref_scores_2d: np.ndarray | None = None,
) -> dict:
    """Evaluate (5, n_train) out-of-fold predictions on 5x5 Repeated StratifiedGroupKFold (25 folds)."""
    rep_rank_scores = rep_scores if rep_rank_scores is None else rep_rank_scores
    fold_hs, fold_qs, fold_rs, rep_bg_aucs, rep_aucs, rep_rhos = [], [], [], [], [], []
    non_iclp = (train_df["venue"].values != "iclp")
    ids_all = train_df["id"].values
    y_all = train_df["Label"].values
    v_all = train_df["venue"].values
    yr_all = train_df["year_int"].values

    for r_idx in range(len(REP_SEEDS)):
        fcol = train_df[f"rep{r_idx}_fold"].values
        s_r = rep_scores[r_idx]
        rk_r = rep_rank_scores[r_idx]
        ref_r = s_r if ref_scores_2d is None else ref_scores_2d[r_idx]
        for fold in range(5):
            m = (fcol == fold) & non_iclp
            res = evaluate_predictions(ids_all[m], y_all[m], v_all[m], s_r[m], rk_r[m], keep=keep)
            fold_hs.append(res["H"]); fold_qs.append(res["Q"]); fold_rs.append(res["R"])
        pooled = evaluate_predictions(
            ids_all[non_iclp], y_all[non_iclp], v_all[non_iclp],
            s_r[non_iclp], rk_r[non_iclp], keep=keep,
            ref_battleground_mask=battleground_mask(ref_r[non_iclp]),
        )
        rep_aucs.append(pooled["auc"])
        rep_bg_aucs.append(pooled["bg_auc"])
        rep_rhos.append(pooled["spearman"])

    # Test-mix H on mean across 5 repeats
    mean_s = np.mean(rep_scores, axis=0)
    mean_rk = np.mean(rep_rank_scores, axis=0)
    tmix = test_mix_reweighted_h(
        ids_all[non_iclp], y_all[non_iclp], v_all[non_iclp], yr_all[non_iclp],
        mean_s[non_iclp], mean_rk[non_iclp],
        test_venues=test_df["venue"].values, test_years=test_df["year_int"].values, keep=keep,
    )
    return {
        "rep5x5_H": float(np.mean(fold_hs)),
        "rep5x5_H_std": float(np.std(fold_hs)),
        "rep5x5_H_se": float(np.std(fold_hs) / np.sqrt(len(fold_hs))),
        "rep5x5_Q": float(np.mean(fold_qs)),
        "rep5x5_R": float(np.mean(fold_rs)),
        "rep5x5_auc": float(np.mean(rep_aucs)),
        "rep5x5_bg_auc": float(np.mean(rep_bg_aucs)),
        "rep5x5_spearman": float(np.mean(rep_rhos)),
        "rep5x5_test_mix_H": tmix["test_mix_H_mean"],
        "fold_hs": fold_hs,
    }


def handoff_baseline_dicts() -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Return (dev_ridge_a50, conf_ridge_a50, test_ridge_a50) dicts keyed by paper id."""
    stages = load_handoff_stages()
    dev_d, conf_d, test_d = {}, {}, {}
    for st in ("dev0", "dev1", "dev2", "dev3"):
        for qid, val in zip(stages[st]["query_ids"], stages[st]["ridge_a50"]):
            dev_d[str(qid)] = float(val)
    for qid, val in zip(stages["confirmation"]["query_ids"], stages["confirmation"]["ridge_a50"]):
        conf_d[str(qid)] = float(val)
    for qid, val in zip(stages["full"]["query_ids"], stages["full"]["ridge_a50"]):
        test_d[str(qid)] = float(val)
    return dev_d, conf_d, test_d


if __name__ == "__main__":
    tr, te, sa = build_or_load_splits(force=True)
    dev_b, conf_b, _ = handoff_baseline_dicts()
    res = evaluate_handoff_oof(tr, te, dev_b, conf_b, keep=0.60, ref_dev_scores=dev_b, ref_conf_scores=conf_b)
    print("Frozen splits created:", len(tr), "train,", len(te), "test")
    print("Handoff Ridge a50 baseline verification:")
    print(json.dumps(res, indent=2))
