"""Clean-12 Pure-Title + Split Sub-Venue CPU Super-Branch v2 (ZERO noisy tags/gloss contamination).

Cleanly removes the noisy 24-tag + 8-gloss-qualifier block (`Ttr`) that degraded confirmation H by -0.010,
keeping ONLY:
  - Clean-12 Pure-Title embeddings (oai3l__title, oai3l__instr, oai3s__title, specter2__title,
    scincl__title, e5l__title, bge__title, bgem3__title, mxbai__title, qwen3e06__title,
    qwen3e8__title, qwen3e4__title)
  - Explicit Split Sub-Venue OHE (`cav_cavs2020`, `cav_cavs2019`, `cav_saiv`, `eptcs`, `ceur`,
    `kr_kr4hc`, `lpnmr_2022`, `lpnmr_2024`, `kr_ijcai`, `lics_ieee`, `lics_acm`, `cav_springer`, ...)
  - Verified clean structural/residual scalars (`year`, `log_authors`, `no_authors`, `title_len`,
    `is_fm_strict`, `is_proc`, `is_ext_abs`, `has_question`, `is_col_tool`, `is_comp`,
    within-venue `cite_z`, `s2_is_math`, `CAV x (NN, ML, XAI)`, `KR x complexity`)
  - Median-Heuristic Multi-Bandwidth RBF (gamma_m = 1/median(sq_dist_m), 0.5*RBF(0.6g) + 0.5*RBF(1.6g))
  - Orthogonal losses:
      1. Exact Analytical LOO-Huber KRR (delta=0.45)
      2. Exact RKHS Cumulative Ordinal Logistic (via exact eigendecomposition Phi = U Lambda^{1/2})
      3. Median-Heuristic MultiBW SVR (epsilon-insensitive L1)
      4. Primal Cumulative Ordinal Logistic + Primal 5-Class Multinomial Logistic + Primal Ridge
      5. Split-SubVenue Lexical TF-IDF (word + char + author)
"""
from __future__ import annotations

import json
import time

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVR

from boost.clean_cpu import (
    CLEAN9_SPECS,
    CleanFeatureStore,
    build_clean9_kernel,
    fit_loo_huber_krr,
    is_fm_strict,
)
from boost.classical import author_tokens
from boost.metrics import zscore
from boost.protocol import (
    BOOST_DATA,
    REP_SEEDS,
    build_or_load_splits,
    evaluate_handoff_oof,
    evaluate_repeated_cv,
    handoff_baseline_dicts,
    handoff_stage_indices,
)

EXTRA_W2_SPECS = [
    ("qwen3e8__title", 1.00, 1.40),
    ("bgem3__title", 1.00, 1.05),
    ("mxbai__title", 1.00, 0.95),
]

BALANCED_C12_SPECS = [
    ("oai3l__title", 1.0, 1.35),
    ("oai3l__instr", 1.0, 1.00),
    ("oai3s__title", 1.0, 0.85),
    ("specter2__title", 1.0, 1.35),
    ("scincl__title", 1.0, 1.00),
    ("e5l__title", 1.0, 1.30),
    ("bge__title", 1.0, 1.10),
    ("bgem3__title", 1.0, 1.35),
    ("mxbai__title", 1.0, 0.95),
    ("qwen3e06__title", 1.0, 0.90),
    ("qwen3e8__title", 1.0, 0.85),
    ("qwen3e4__title", 1.0, 0.65),
]


def active_clean_specs(fs: CleanFeatureStore, balanced: bool = True) -> list[tuple[str, float, float]]:
    if balanced:
        return [s for s in BALANCED_C12_SPECS if fs.has_emb(s[0])]
    specs = [s for s in CLEAN9_SPECS if fs.has_emb(s[0])]
    for s in EXTRA_W2_SPECS:
        if fs.has_emb(s[0]):
            specs.append(s)
    return specs


def build_median_clean_kernel(
    fs: CleanFeatureStore,
    tr_ids: list[str],
    va_ids: list[str],
    specs: list[tuple[str, float, float]],
    meta_weight: float = 0.95,
    author_weight: float = 0.0,
    matern_mix: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Median-Heuristic Multi-Bandwidth RBF (+ optional Matern-1/2 & co-author kernel) strictly calibrated on tr_ids."""
    Mtr, Mva = fs.rich_split_meta(tr_ids, va_ids)
    Ktr = meta_weight * (Mtr @ Mtr.T) + 1.0
    Kva = meta_weight * (Mva @ Mtr.T) + 1.0
    iu = np.triu_indices(len(tr_ids), k=1)
    for name, _, wt in specs:
        if not fs.has_emb(name):
            continue
        Xtr = fs.get_emb(name, tr_ids)
        Xva = fs.get_emb(name, va_ids)
        sq_tr = np.maximum(0.0, 2.0 - 2.0 * (Xtr @ Xtr.T))
        med = float(np.median(sq_tr[iu])) if len(iu[0]) > 0 else 1.0
        g = 1.0 / max(med, 0.05)
        sq_va = np.maximum(0.0, 2.0 - 2.0 * (Xva @ Xtr.T))
        k_rbf_tr = 0.5 * np.exp(-0.6 * g * sq_tr) + 0.5 * np.exp(-1.6 * g * sq_tr)
        k_rbf_va = 0.5 * np.exp(-0.6 * g * sq_va) + 0.5 * np.exp(-1.6 * g * sq_va)
        if matern_mix > 0.0:
            d_tr = np.sqrt(sq_tr)
            d_va = np.sqrt(sq_va)
            gd = 1.0 / max(float(np.median(d_tr[iu])) if len(iu[0]) > 0 else 1.0, 0.1)
            Ktr += wt * ((1.0 - matern_mix) * k_rbf_tr + matern_mix * np.exp(-gd * d_tr))
            Kva += wt * ((1.0 - matern_mix) * k_rbf_va + matern_mix * np.exp(-gd * d_va))
        else:
            Ktr += wt * k_rbf_tr
            Kva += wt * k_rbf_va
    if author_weight > 0.0:
        av = TfidfVectorizer(tokenizer=lambda x: x, preprocessor=lambda x: x, token_pattern=None, lowercase=False, min_df=2, binary=True)
        Atr = av.fit_transform([fs.union_author_tokens(i) for i in tr_ids])
        Ava = av.transform([fs.union_author_tokens(i) for i in va_ids])
        Ktr = Ktr + author_weight * (Atr @ Atr.T).toarray()
        Kva = Kva + author_weight * (Ava @ Atr.T).toarray()
    return Ktr, Kva


def rkhs_feature_map(Ktr: np.ndarray, Kva: np.ndarray, eps: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """Exact PSD RKHS map Phi_tr = U Lambda^{1/2}, Phi_va = Kva U Lambda^{-1/2} (zero Gram scaling distortion)."""
    vals, vecs = np.linalg.eigh(0.5 * (Ktr + Ktr.T))
    keep = vals > eps
    v = vals[keep]
    U = vecs[:, keep]
    inv_sqrt = 1.0 / np.sqrt(v)
    return U * np.sqrt(v)[None, :], (Kva @ U) * inv_sqrt[None, :]


def fit_rkhs_ordinal_logit(
    Ktr: np.ndarray,
    Kva: np.ndarray,
    y_tr: np.ndarray,
    C: float = 1.80,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Kernel Cumulative Ordinal Logistic (P(y>1)..P(y>4)) in the Multi-Bandwidth RBF RKHS."""
    Ptr, Pva = rkhs_feature_map(Ktr, Kva)
    cprobs = []
    for k in (1, 2, 3, 4):
        yb = (y_tr > k).astype(int)
        if np.unique(yb).size < 2:
            cprobs.append(np.full(len(Pva), float(yb[0]), dtype=np.float64))
            continue
        clf = LogisticRegression(C=C, max_iter=500, tol=5e-4)
        clf.fit(Ptr, yb, sample_weight=sample_weight)
        cprobs.append(clf.predict_proba(Pva)[:, 1])
    cprobs = np.column_stack(cprobs)
    return cprobs.mean(axis=1), cprobs[:, 0]


def fit_clean_primal_ordinal_logit(
    fs: CleanFeatureStore,
    tr_ids: list[str],
    y_tr: np.ndarray,
    va_ids: list[str],
    C: float = 0.40,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Primal Cumulative Ordinal Logistic on Clean-12 L2-normalized pure-title embeddings + split meta."""
    Mtr, Mva = fs.rich_split_meta(tr_ids, va_ids)
    parts_tr, parts_va = [0.75 * Mtr], [0.75 * Mva]
    for name, _, wt in active_clean_specs(fs, balanced=True):
        s = np.sqrt(wt)
        parts_tr.append(s * fs.get_emb(name, tr_ids))
        parts_va.append(s * fs.get_emb(name, va_ids))
    Xtr = np.hstack(parts_tr)
    Xva = np.hstack(parts_va)
    cprobs = []
    for k in (1, 2, 3, 4):
        yb = (y_tr > k).astype(int)
        if np.unique(yb).size < 2:
            cprobs.append(np.full(len(Xva), float(yb[0]), dtype=np.float64))
            continue
        clf = LogisticRegression(C=C, max_iter=500, tol=5e-4)
        clf.fit(Xtr, yb, sample_weight=sample_weight)
        cprobs.append(clf.predict_proba(Xva)[:, 1])
    cprobs = np.column_stack(cprobs)
    return cprobs.mean(axis=1), cprobs[:, 0]


def fit_clean_primal_logit(
    fs: CleanFeatureStore,
    tr_ids: list[str],
    y_tr: np.ndarray,
    va_ids: list[str],
    C: float = 0.40,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Primal 5-Class Multinomial Logistic on Clean-12 L2-normalized pure-title embeddings + split meta."""
    Mtr, Mva = fs.rich_split_meta(tr_ids, va_ids)
    parts_tr, parts_va = [0.75 * Mtr], [0.75 * Mva]
    for name, _, wt in active_clean_specs(fs, balanced=True):
        s = np.sqrt(wt)
        parts_tr.append(s * fs.get_emb(name, tr_ids))
        parts_va.append(s * fs.get_emb(name, va_ids))
    Xtr = np.hstack(parts_tr)
    Xva = np.hstack(parts_va)
    clf = LogisticRegression(C=C, max_iter=600, tol=5e-4)
    clf.fit(Xtr, y_tr, sample_weight=sample_weight)
    probs = clf.predict_proba(Xva)
    classes = clf.classes_.astype(np.float64)
    gain = probs @ ((classes - 1.0) / 4.0)
    cls_list = list(clf.classes_)
    pgood = 1.0 - probs[:, cls_list.index(1)] if 1 in cls_list else np.ones(len(Xva), dtype=np.float64)
    return gain, pgood


def fit_clean_primal_ridge(
    fs: CleanFeatureStore,
    tr_ids: list[str],
    y_tr: np.ndarray,
    va_ids: list[str],
    alpha: float = 22.0,
) -> tuple[np.ndarray, np.ndarray]:
    Mtr, Mva = fs.rich_split_meta(tr_ids, va_ids)
    parts_tr, parts_va = [0.75 * Mtr], [0.75 * Mva]
    for name, _, wt in active_clean_specs(fs, balanced=True):
        s = np.sqrt(wt)
        parts_tr.append(s * fs.get_emb(name, tr_ids))
        parts_va.append(s * fs.get_emb(name, va_ids))
    Xtr = np.hstack(parts_tr)
    Xva = np.hstack(parts_va)
    g = Ridge(alpha=alpha).fit(Xtr, (y_tr - 1.0) / 4.0).predict(Xva)
    p = Ridge(alpha=alpha * 1.25).fit(Xtr, (y_tr > 1).astype(np.float64)).predict(Xva)
    return g, p


def fit_clean_lexical(
    fs: CleanFeatureStore,
    tr_ids: list[str],
    y_tr: np.ndarray,
    va_ids: list[str],
    alpha: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure title TF-IDF (word + char + authors) + Split Sub-Venue metadata (no noisy gloss TF-IDF)."""
    tr_t = [fs.id_to_row[i]["title"] for i in tr_ids]
    va_t = [fs.id_to_row[i]["title"] for i in va_ids]
    tr_a = [fs.union_author_tokens(i) for i in tr_ids]
    va_a = [fs.union_author_tokens(i) for i in va_ids]
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    av = TfidfVectorizer(tokenizer=lambda x: x, preprocessor=lambda x: x, token_pattern=None, lowercase=False, min_df=2)
    Mtr, Mva = fs.rich_split_meta(tr_ids, va_ids)
    Xtr = sp.hstack([wv.fit_transform(tr_t), cv.fit_transform(tr_t), av.fit_transform(tr_a), sp.csr_matrix(0.55 * Mtr)], format="csr")
    Xva = sp.hstack([wv.transform(va_t), cv.transform(va_t), av.transform(va_a), sp.csr_matrix(0.55 * Mva)], format="csr")
    g = Ridge(alpha=alpha, solver="lsqr", tol=1e-7).fit(Xtr, (y_tr - 1.0) / 4.0).predict(Xva)
    p = LogisticRegression(C=0.6, max_iter=500).fit(Xtr, (y_tr > 1).astype(int)).predict_proba(Xva)[:, 1]
    return g, p


def run_clean_cpu_v2(run_rep5x5: bool = True, *, training_data=None, output=None) -> dict:
    predictions_only = training_data is not None
    if predictions_only:
        tr_df, te_df = training_data
    else:
        tr_df, te_df, _ = build_or_load_splits()
    fs = CleanFeatureStore(tr_df, te_df)
    if not predictions_only:
        dev_base, conf_base, _ = handoff_baseline_dicts()

    ids_tr = tr_df["id"].values
    y_tr_all = tr_df["Label"].values
    venues_tr = tr_df["venue"].values
    non_iclp = (venues_tr != "iclp")
    te_ids = te_df["id"].values.tolist()

    specs_bal = active_clean_specs(fs, balanced=True)
    if predictions_only and len(specs_bal) != len(BALANCED_C12_SPECS):
        raise ValueError("Clean-C12 requires all 12 embeddings")
    print(f"[clean_v2] Active Clean-12 embeddings ({len(specs_bal)}): {[s[0] for s in specs_bal]}", flush=True)

    def make_med_krr_huber(alpha=1.80, delta=0.45, w_iclp=0.0, meta_w=0.95, auth_w=0.0, matern_mix=0.0):
        def fn(tr_ix, va_ids):
            tr_ids = ids_tr[tr_ix].tolist()
            y_tr = y_tr_all[tr_ix]
            sw = np.where(venues_tr[tr_ix] == "iclp", w_iclp, 1.0) if w_iclp > 0 else None
            Ktr, Kva = build_median_clean_kernel(
                fs, tr_ids, va_ids, specs=specs_bal, meta_weight=meta_w, author_weight=auth_w, matern_mix=matern_mix
            )
            g = fit_loo_huber_krr(Ktr, Kva, (y_tr - 1.0) / 4.0, alpha=alpha, delta=delta, base_weight=sw)
            p = fit_loo_huber_krr(Ktr, Kva, (y_tr > 1).astype(np.float64), alpha=alpha * 1.25, delta=0.60, base_weight=sw)
            return g, p
        return fn

    def make_rkhs_ord(C=1.80, w_iclp=0.0, meta_w=0.95, auth_w=0.0, matern_mix=0.0):
        def fn(tr_ix, va_ids):
            tr_ids = ids_tr[tr_ix].tolist()
            y_tr = y_tr_all[tr_ix]
            sw = np.where(venues_tr[tr_ix] == "iclp", w_iclp, 1.0) if w_iclp > 0 else None
            Ktr, Kva = build_median_clean_kernel(
                fs, tr_ids, va_ids, specs=specs_bal, meta_weight=meta_w, author_weight=auth_w, matern_mix=matern_mix
            )
            return fit_rkhs_ordinal_logit(Ktr, Kva, y_tr, C=C, sample_weight=sw)
        return fn

    def make_med_svr(C=0.35, eps=0.05, w_iclp=0.10, meta_w=0.95, auth_w=0.35, matern_mix=0.5):
        def fn(tr_ix, va_ids):
            tr_ids = ids_tr[tr_ix].tolist()
            y_tr = y_tr_all[tr_ix]
            sw = np.where(venues_tr[tr_ix] == "iclp", w_iclp, 1.0) if w_iclp > 0 else None
            Ktr, Kva = build_median_clean_kernel(
                fs, tr_ids, va_ids, specs=specs_bal, meta_weight=meta_w, author_weight=auth_w, matern_mix=matern_mix
            )
            g = SVR(kernel="precomputed", C=C, epsilon=eps).fit(Ktr, (y_tr - 1.0) / 4.0, sample_weight=sw).predict(Kva)
            p = SVR(kernel="precomputed", C=C, epsilon=0.08).fit(Ktr, (y_tr > 1).astype(np.float64), sample_weight=sw).predict(Kva)
            return g, p
        return fn

    def make_primal_ord(C=0.40, w_iclp=0.10):
        def fn(tr_ix, va_ids):
            tr_ids = ids_tr[tr_ix].tolist()
            y_tr = y_tr_all[tr_ix]
            sw = np.where(venues_tr[tr_ix] == "iclp", w_iclp, 1.0) if w_iclp > 0 else None
            return fit_clean_primal_ordinal_logit(fs, tr_ids, y_tr, va_ids, C=C, sample_weight=sw)
        return fn

    def make_logit(C=0.40, w_iclp=0.10):
        def fn(tr_ix, va_ids):
            tr_ids = ids_tr[tr_ix].tolist()
            y_tr = y_tr_all[tr_ix]
            sw = np.where(venues_tr[tr_ix] == "iclp", w_iclp, 1.0) if w_iclp > 0 else None
            return fit_clean_primal_logit(fs, tr_ids, y_tr, va_ids, C=C, sample_weight=sw)
        return fn

    def make_lex(alpha=3.0):
        def fn(tr_ix, va_ids):
            return fit_clean_lexical(fs, ids_tr[tr_ix].tolist(), y_tr_all[tr_ix], va_ids, alpha=alpha)
        return fn

    # Compact, genuinely orthogonal Family B models (no 11-copy flooding, zero StandardScaler rare-flag explosions!)
    models = {
        "c12_matern_huber_auth_iclp10": (make_med_krr_huber(alpha=1.80, delta=0.45, w_iclp=0.10, meta_w=0.95, auth_w=0.35, matern_mix=0.5), False),
        "c12_matern_rkhs_ord_auth_iclp10": (make_rkhs_ord(C=1.80, w_iclp=0.10, meta_w=0.95, auth_w=0.35, matern_mix=0.5), False),
        "c12_rbf_huber_krr_bal": (make_med_krr_huber(alpha=1.80, delta=0.45, w_iclp=0.0, meta_w=0.95, auth_w=0.0, matern_mix=0.0), True),
        "c12_matern_svr_auth_iclp10": (make_med_svr(C=0.35, eps=0.05, w_iclp=0.10, meta_w=0.95, auth_w=0.35, matern_mix=0.5), False),
        "c12_primal_ord_logit_iclp10": (make_primal_ord(C=0.40, w_iclp=0.10), False),
        "c12_primal_logit_iclp10": (make_logit(C=0.40, w_iclp=0.10), False),
        "c12_clean_lexical": (make_lex(alpha=3.0), True),
    }

    saved = {}
    summary = {}
    for name, (fn, no_iclp) in models.items():
        t0 = time.time()
        dev_g, dev_p, conf_g, conf_p = {}, {}, {}, {}
        for st in ("dev0", "dev1", "dev2", "dev3", "confirmation"):
            tr_ix, va_ix = handoff_stage_indices(tr_df, st, no_iclp=no_iclp)
            va_ni = [i for i in va_ix if non_iclp[i]]
            gp, pp = fn(tr_ix, ids_tr[va_ni].tolist())
            tg, tp = (conf_g, conf_p) if st == "confirmation" else (dev_g, dev_p)
            for pid, gv, pv in zip(ids_tr[va_ni], gp, pp):
                tg[str(pid)] = float(gv)
                tp[str(pid)] = float(pv)

        full_ix, _ = handoff_stage_indices(tr_df, "full", no_iclp=no_iclp)
        te_g, te_p = fn(full_ix, te_ids)

        saved[name] = {
            "dev_gain": dev_g, "dev_pgood": dev_p,
            "conf_gain": conf_g, "conf_pgood": conf_p,
            "test_gain": {pid: float(v) for pid, v in zip(te_ids, te_g)},
            "test_pgood": {pid: float(v) for pid, v in zip(te_ids, te_p)},
        }
        if predictions_only:
            print(f"Clean-C12: {name} done ({time.time() - t0:.1f}s)", flush=True)
            continue

        ev = evaluate_handoff_oof(tr_df, te_df, dev_g, conf_g, ref_dev_scores=dev_base, ref_conf_scores=conf_base)
        dev_2h = {}
        for st in ("dev0", "dev1", "dev2", "dev3"):
            sids = tr_df.loc[(tr_df["handoff_stage"] == st) & non_iclp, "id"].values
            s = zscore(np.array([dev_g[i] for i in sids])) + 0.25 * zscore(np.array([dev_p[i] for i in sids]))
            for i, v in zip(sids, s):
                dev_2h[i] = float(v)
        cids = tr_df.loc[(tr_df["handoff_stage"] == "confirmation") & non_iclp, "id"].values
        cs = zscore(np.array([conf_g[i] for i in cids])) + 0.25 * zscore(np.array([conf_p[i] for i in cids]))
        conf_2h = {i: float(v) for i, v in zip(cids, cs)}
        ev2 = evaluate_handoff_oof(tr_df, te_df, dev_2h, conf_2h, dev_g, conf_g, ref_dev_scores=dev_base, ref_conf_scores=conf_base)

        rep_res = None
        if run_rep5x5 and name in ("c12_matern_huber_auth_iclp10",):
            rep_g = np.zeros((len(REP_SEEDS), len(tr_df)))
            for r_idx in range(len(REP_SEEDS)):
                fcol = tr_df[f"rep{r_idx}_fold"].values
                for fold in range(5):
                    tr_ix = np.flatnonzero((fcol != fold) & (non_iclp if no_iclp else True))
                    va_ix = np.flatnonzero((fcol == fold) & non_iclp)
                    gp, _ = fn(tr_ix, ids_tr[va_ix].tolist())
                    rep_g[r_idx, va_ix] = gp
            rep_res = evaluate_repeated_cv(tr_df, te_df, rep_g, rep_g, keep=0.60)
            rep_res.pop("fold_hs", None)

        summary[name] = {
            "dev_H": ev["dev_H"], "conf_H": ev["conf_H"], "all5_H": ev["all5_H"],
            "dev_auc": ev["dev_auc"], "dev_bg_auc": ev["dev_bg_auc"], "dev_tmix": ev["dev_test_mix_H"],
            "dev_2h_H": ev2["dev_H"], "conf_2h_H": ev2["conf_H"], "all5_2h_H": ev2["all5_H"],
            "rep5x5": rep_res, "seconds": round(time.time() - t0, 1),
        }
        rstr = f"5x5={rep_res['rep5x5_H']:.5f}±{rep_res['rep5x5_H_se']:.4f}" if rep_res else ""
        print(
            f"[clean_v2] {name:28s} | dev={ev['dev_H']:.5f}(2h={ev2['dev_H']:.5f}) "
            f"conf={ev['conf_H']:.5f}(2h={ev2['conf_H']:.5f}) all5={ev['all5_H']:.5f} "
            f"AUC={ev['dev_auc']:.4f} bgAUC={ev['dev_bg_auc']:.4f} tmix={ev['dev_test_mix_H']:.5f} {rstr} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    out_path = output if predictions_only else BOOST_DATA / "clean_cpu_v2_preds.json"
    out_path.write_text(json.dumps(saved))
    if predictions_only:
        return saved
    (BOOST_DATA / "clean_cpu_v2_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[clean_v2] Saved {out_path}", flush=True)
    return summary


if __name__ == "__main__":
    run_clean_cpu_v2(run_rep5x5=True)
