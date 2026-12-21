"""Competition metric H/Q/R, two-head selection, Battleground AUC, Venue AUC, Test-mix H."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = float(np.std(x))
    return (x - float(np.mean(x))) / sd if sd > 1e-12 else np.zeros_like(x)


def rank_pct(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(x, dtype=np.float64)
    ranks[order] = (np.arange(len(x), dtype=np.float64) + 0.5) / max(1, len(x))
    return ranks


def order_indices(ids: np.ndarray, priority: np.ndarray) -> np.ndarray:
    ids = np.asarray(ids)
    priority = np.asarray(priority, dtype=np.float64)
    keep = np.flatnonzero(priority > 0)
    keys = sorted(keep, key=lambda i: (-priority[i], str(ids[i])))
    return np.array(keys, dtype=int)


def h_score(ids, priority, labels) -> tuple[float, float, float]:
    labels = np.asarray(labels, dtype=np.int64)
    idx = order_indices(ids, priority)
    worthwhile = int((labels > 1).sum())
    if len(idx) == 0 or worthwhile == 0:
        return 0.0, 0.0, 0.0
    g = (labels[idx] - 1.0) / 4.0
    w = 1.0 / np.log2(np.arange(1, len(idx) + 1, dtype=np.float64) + 1.0)
    q = float((w * g).sum() / w.sum())
    r = float((labels[idx] > 1).sum() / worthwhile)
    h = 0.0 if (q == 0.0 or r == 0.0) else 2.0 * q * r / (q + r)
    return h, q, r


def make_priority(
    select_scores: np.ndarray,
    keep: float = 0.60,
    rank_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Select top `round(keep * n)` papers by `select_scores`; order kept papers by `rank_scores`."""
    select_scores = np.asarray(select_scores, dtype=np.float64)
    rank_scores = select_scores if rank_scores is None else np.asarray(rank_scores, dtype=np.float64)
    n = len(select_scores)
    k = int(round(keep * n))
    pri = np.zeros(n, dtype=np.float64)
    if k <= 0:
        return pri
    k = min(k, n)
    top_idx = np.argsort(-select_scores, kind="mergesort")[:k]
    kept_rank = rank_scores[top_idx]
    shifted = kept_rank - float(np.min(kept_rank)) + 1.0
    pri[top_idx] = shifted
    return pri


def battleground_mask(ref_scores: np.ndarray, lo: float = 0.25, hi: float = 0.55) -> np.ndarray:
    """Fixed battleground mask around the 60% selection cutoff (rank percentile 0.25..0.55)."""
    pct = rank_pct(ref_scores)
    return (pct >= lo) & (pct <= hi)


def evaluate_predictions(
    ids: np.ndarray,
    y: np.ndarray,
    venues: np.ndarray,
    select_scores: np.ndarray,
    rank_scores: np.ndarray | None = None,
    keep: float = 0.60,
    ref_battleground_mask: np.ndarray | None = None,
) -> dict:
    """Compute comprehensive metrics on a single evaluation set."""
    y = np.asarray(y, dtype=np.int64)
    venues = np.asarray(venues)
    select_scores = np.asarray(select_scores, dtype=np.float64)
    rank_scores = select_scores if rank_scores is None else np.asarray(rank_scores, dtype=np.float64)
    pri = make_priority(select_scores, keep=keep, rank_scores=rank_scores)
    h, q, r = h_score(ids, pri, y)
    y_bin = (y > 1).astype(np.int64)
    auc_all = float(roc_auc_score(y_bin, select_scores)) if len(np.unique(y_bin)) > 1 else np.nan
    rho = float(spearmanr(rank_scores, y).statistic)

    bg_mask = battleground_mask(select_scores) if ref_battleground_mask is None else ref_battleground_mask
    if bg_mask.sum() > 0 and len(np.unique(y_bin[bg_mask])) > 1:
        bg_auc = float(roc_auc_score(y_bin[bg_mask], select_scores[bg_mask]))
    else:
        bg_auc = np.nan

    venue_auc = {}
    for v in ("cav", "lics", "kr", "lpnmr"):
        vm = venues == v
        if vm.sum() >= 5 and len(np.unique(y_bin[vm])) > 1:
            venue_auc[v] = float(roc_auc_score(y_bin[vm], select_scores[vm]))
    return {
        "H": h,
        "Q": q,
        "R": r,
        "auc": auc_all,
        "bg_auc": bg_auc,
        "spearman": rho,
        "venue_auc": venue_auc,
    }


def test_mix_reweighted_h(
    ids: np.ndarray,
    y: np.ndarray,
    venues: np.ndarray,
    years: np.ndarray,
    select_scores: np.ndarray,
    rank_scores: np.ndarray | None = None,
    test_venues: np.ndarray | None = None,
    test_years: np.ndarray | None = None,
    keep: float = 0.60,
    n_draws: int = 200,
    sample_size: int = 298,
    seed: int = 2026,
) -> dict[str, float]:
    """Bootstrap-sample 298-paper lists matching Test.csv's (venue, year>=2022) distribution."""
    ids = np.asarray(ids)
    y = np.asarray(y, dtype=np.int64)
    venues = np.asarray(venues)
    years = np.asarray(years, dtype=np.int64)
    select_scores = np.asarray(select_scores, dtype=np.float64)
    rank_scores = select_scores if rank_scores is None else np.asarray(rank_scores, dtype=np.float64)

    def strata_labels(vs, yrs):
        return np.array([f"{v}_{'new' if int(yr) >= 2022 else 'old'}" for v, yr in zip(vs, yrs)])

    src_strata = strata_labels(venues, years)
    if test_venues is not None and test_years is not None:
        tgt_strata = strata_labels(test_venues, test_years)
    else:
        tgt_strata = src_strata

    uniq, counts = np.unique(tgt_strata, return_counts=True)
    probs = counts / counts.sum()
    target_counts = np.round(probs * sample_size).astype(int)
    # Adjust rounding error to hit sample_size exactly
    diff = sample_size - int(target_counts.sum())
    if diff != 0:
        target_counts[np.argmax(counts)] += diff

    pools = {s: np.flatnonzero(src_strata == s) for s in uniq}
    rng = np.random.default_rng(seed)
    hs = []
    for _ in range(n_draws):
        chosen = []
        for s, cnt in zip(uniq, target_counts):
            pool = pools.get(s, np.array([], dtype=int))
            if cnt <= 0 or len(pool) == 0:
                continue
            replace = cnt > len(pool)
            chosen.append(rng.choice(pool, size=cnt, replace=replace))
        ix = np.concatenate(chosen)
        pri = make_priority(select_scores[ix], keep=keep, rank_scores=rank_scores[ix])
        hs.append(h_score(ids[ix], pri, y[ix])[0])
    return {"test_mix_H_mean": float(np.mean(hs)), "test_mix_H_std": float(np.std(hs))}


test_mix_reweighted_h.__test__ = False
