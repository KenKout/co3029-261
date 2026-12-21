"""Track 1 + Track 4: Multi-Kernel Embedding Models, Enhanced Lexical, GBDT Interactions & kNN Density.

Evaluates every model strictly leak-free on BOTH:
  - Track 0: 5x5 Repeated StratifiedGroupKFold (25 folds on all 2,494 rows, scored on non-ICLP)
  - Handoff 6-stage protocol (dev0..3 without confirmation, confirmation, full -> Test.csv)

All features (TF-IDF, scalers, within-venue citation velocity z-scores, kNN neighbors) are fitted
strictly inside each training fold. Duplicate paper groups are never split across train/val.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from boost.metrics import zscore
from boost.protocol import (
    BOOST_DATA,
    REP_SEEDS,
    ROOT,
    build_or_load_splits,
    evaluate_handoff_oof,
    evaluate_repeated_cv,
    handoff_baseline_dicts,
    handoff_stage_indices,
)

EMB_DIR = ROOT / "data" / "emb"
GPU_EMB_DIR = BOOST_DATA / "gpu_embs"
TAGS_CSV = ROOT / "data" / "llm" / "tags.csv"
S2_JSONL = ROOT / "data" / "external" / "s2.jsonl"
GLOSS_CSV = BOOST_DATA / "gloss_and_qualifiers.csv"

PROCEEDINGS_RE = re.compile(r"\b(?:proceedings|conference|workshop|volume|edition)\b|\d{4},", re.I)
EXT_ABSTRACT_RE = re.compile(r"\(extended abstract\)|\bextended abstract\b", re.I)
PLAIN_ABSTRACT_RE = re.compile(r"\(abstract\)", re.I)
INVITED_RE = re.compile(r"\binvited\s+(?:talk|paper|lecture|keynote|tutorial)\b|\(invited\b", re.I)
SHORT_PAPER_RE = re.compile(r"\bshort\s+paper\b|\(short\)", re.I)
COMPETITION_RE = re.compile(r"\bcompetition\b", re.I)
COMPLEXITY_RE = re.compile(r"\b(?:complexity|decidability|undecidability|np-complete|pspace|parameterized)\b", re.I)
COLON_TOOL_RE = re.compile(r"^[A-Z][A-Za-z0-9\-]{1,18}:")


def author_tokens(s: str) -> list[str]:
    return [a.strip().casefold() for a in str(s).split(",") if a.strip()]


class FeatureStore:
    """Loads label-free metadata, tags, Track 4 glosses/qualifiers, S2 citation rates, and frozen embeddings."""

    def __init__(self, train_df: pd.DataFrame, test_df: pd.DataFrame):
        self.train_df = train_df.reset_index(drop=True)
        self.test_df = test_df.reset_index(drop=True)
        self.all_df = pd.concat([self.train_df, self.test_df], ignore_index=True)
        self.id_to_row = {r["id"]: r for r in self.all_df.to_dict("records")}

        # Load LLM 24 tags
        tags = pd.read_csv(TAGS_CSV)
        tags["id"] = tags["id"].astype(str)
        self.tag_cols = [c for c in tags.columns if c not in ("id", "keywords")]
        self.tags_by_id = tags.set_index("id")[self.tag_cols].fillna(0.0)

        # Load Track 4 uniform gloss + 8 qualifiers
        if GLOSS_CSV.exists():
            gl = pd.read_csv(GLOSS_CSV, keep_default_na=False)
            gl["id"] = gl["id"].astype(str)
            self.qual_cols = [c for c in gl.columns if c.startswith("q_")]
            for c in self.qual_cols:
                gl[c] = gl[c].astype(float)
            self.gloss_by_id = gl.set_index("id")
        else:
            self.qual_cols = []
            self.gloss_by_id = None

        # Load S2 citation counts (verified 96-100% uniform coverage across train & test!)
        s2_map = {}
        if S2_JSONL.exists():
            with open(S2_JSONL) as f:
                for line in f:
                    d = json.loads(line)
                    s2_map[str(d["id"])] = d.get("citationCount")
        self.s2_cites = s2_map

        # Embedding lookup index
        emb_ids = np.load(EMB_DIR / "ids.npy").astype(str)
        self.emb_pos = {i: idx for idx, i in enumerate(emb_ids)}
        self._emb_cache: dict[str, np.ndarray] = {}

        # Optional GPU embeddings from Kaggle Kernel 2
        self.gpu_emb_dir = GPU_EMB_DIR
        self.gpu_emb_pos = None
        if (self.gpu_emb_dir / "emb_ids.npy").exists():
            gids = np.load(self.gpu_emb_dir / "emb_ids.npy").astype(str)
            self.gpu_emb_pos = {i: idx for idx, i in enumerate(gids)}

    def has_emb(self, name: str) -> bool:
        return (EMB_DIR / f"{name}.npy").exists() or (self.gpu_emb_dir / f"{name}.npy").exists()

    def get_emb(self, name: str, ids: list[str]) -> np.ndarray:
        if name not in self._emb_cache:
            p_local = EMB_DIR / f"{name}.npy"
            p_gpu = self.gpu_emb_dir / f"{name}.npy"
            if p_local.exists():
                arr = np.load(p_local).astype(np.float64)
                pos = self.emb_pos
            elif p_gpu.exists() and self.gpu_emb_pos is not None:
                arr = np.load(p_gpu).astype(np.float64)
                pos = self.gpu_emb_pos
            else:
                raise FileNotFoundError(f"Embedding {name} not found")
            arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
            self._emb_cache[name] = (arr, pos)
        arr, pos = self._emb_cache[name]
        return arr[[pos[str(i)] for i in ids]]

    def _raw_cite_rate(self, pid: str) -> tuple[float, float]:
        r = self.id_to_row[pid]
        c = self.s2_cites.get(pid)
        if c is None:
            return np.nan, 1.0
        age = max(1.0, 2026.0 - float(r["year_int"]))
        return float(np.log1p(float(c) / age)), 0.0

    def structural_meta(self, tr_ids: list[str], va_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Leak-free metadata + structural residual features + within-venue citation velocity z-score."""
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

        def cat_rows(ids):
            out = []
            for i in ids:
                r = self.id_to_row[i]
                doi = str(r["doi"])
                if "semanticscholar" in doi.lower():
                    dsrc = "s2"
                else:
                    m = re.match(r"^(10\.\d+)", doi)
                    dsrc = m.group(1) if m else "other"
                out.append([r["venue"], dsrc])
            return out

        tr_cat = ohe.fit_transform(cat_rows(tr_ids))
        va_cat = ohe.transform(cat_rows(va_ids))

        # Fit within-venue citation velocity mean/std strictly on tr_ids
        tr_rates = {}
        for i in tr_ids:
            v = self.id_to_row[i]["venue"]
            cr, miss = self._raw_cite_rate(i)
            if not miss:
                tr_rates.setdefault(v, []).append(cr)
        v_stats = {
            v: (float(np.mean(vals)), max(float(np.std(vals)), 0.25))
            for v, vals in tr_rates.items() if vals
        }
        g_all = [x for vals in tr_rates.values() for x in vals]
        g_mean = float(np.mean(g_all)) if g_all else 0.0
        g_std = max(float(np.std(g_all)), 0.25) if g_all else 1.0

        def split_num_bin(ids):
            cont_rows, bin_rows = [], []
            for i in ids:
                r = self.id_to_row[i]
                title = str(r["title"])
                v = r["venue"]
                n_auth = len(author_tokens(r["authors"]))
                yr = (min(max(int(r["year_int"]), 2016), 2025) - 2020.0) / 5.0
                is_proc = float(bool(PROCEEDINGS_RE.search(title)))
                is_ext_abs = float(bool(EXT_ABSTRACT_RE.search(title)))
                has_q = float("?" in title)
                is_col_tool = float(bool(COLON_TOOL_RE.search(title)))
                is_comp = float(bool(COMPLEXITY_RE.search(title)))
                cr, cr_miss = self._raw_cite_rate(i)
                mu, sd = v_stats.get(v, (g_mean, g_std))
                cite_z = 0.0 if cr_miss else float(np.clip((cr - mu) / sd, -2.5, 2.5))

                nn = float(self.tags_by_id.loc[i, "neural_networks"]) if i in self.tags_by_id.index else 0.0
                ml = float(self.tags_by_id.loc[i, "machine_learning"]) if i in self.tags_by_id.index else 0.0
                xai = float(self.tags_by_id.loc[i, "explainability"]) if i in self.tags_by_id.index else 0.0
                is_cav = float(v == "cav")
                is_kr = float(v == "kr")
                is_lics = float(v == "lics")
                q_comp = float(self.gloss_by_id.loc[i, "q_complexity_hardness"]) if self.gloss_by_id is not None else 0.0
                q_tool = float(self.gloss_by_id.loc[i, "q_prover_ontology_tool"]) if self.gloss_by_id is not None else 0.0
                q_nsai = float(self.gloss_by_id.loc[i, "q_neuro_symbolic_ai"]) if self.gloss_by_id is not None else 0.0
                q_abs = float(self.gloss_by_id.loc[i, "q_abstract_or_frontmatter"]) if self.gloss_by_id is not None else 0.0

                cont_rows.append([yr, np.log1p(n_auth), np.log1p(len(title.split())), cite_z])
                bin_rows.append([
                    float(n_auth == 0), is_proc, is_ext_abs, has_q, is_col_tool, is_comp,
                    is_cav * np.clip(nn / 3.0, 0.0, 1.0), is_cav * np.clip(ml / 3.0, 0.0, 1.0),
                    is_cav * np.clip(xai / 3.0, 0.0, 1.0), is_cav * np.clip(q_nsai / 3.0, 0.0, 1.0),
                    is_kr * np.clip(q_comp / 3.0, 0.0, 1.0), is_kr * np.clip(q_tool / 3.0, 0.0, 1.0),
                    is_lics * np.clip(q_nsai / 3.0, 0.0, 1.0), np.clip(q_abs / 3.0, 0.0, 1.0),
                ])
            return np.asarray(cont_rows, dtype=np.float64), np.asarray(bin_rows, dtype=np.float64)

        tr_cont_raw, tr_bin = split_num_bin(tr_ids)
        va_cont_raw, va_bin = split_num_bin(va_ids)
        sc = StandardScaler().fit(tr_cont_raw)
        tr_cont = np.clip(sc.transform(tr_cont_raw), -2.5, 2.5)
        va_cont = np.clip(sc.transform(va_cont_raw), -2.5, 2.5)
        return (
            np.hstack([tr_cat, 0.22 * tr_cont, 0.35 * tr_bin]),
            np.hstack([va_cat, 0.22 * va_cont, 0.35 * va_bin]),
        )

    def tag_qual_matrix(self, tr_ids: list[str], va_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
        t_tr = self.tags_by_id.loc[tr_ids, self.tag_cols].values.astype(np.float64)
        t_va = self.tags_by_id.loc[va_ids, self.tag_cols].values.astype(np.float64)
        if self.gloss_by_id is not None and self.qual_cols:
            q_tr = self.gloss_by_id.loc[tr_ids, self.qual_cols].values.astype(np.float64)
            q_va = self.gloss_by_id.loc[va_ids, self.qual_cols].values.astype(np.float64)
            t_tr = np.hstack([t_tr, q_tr])
            t_va = np.hstack([t_va, q_va])
        sc = StandardScaler().fit(t_tr)
        return sc.transform(t_tr), sc.transform(t_va)


def rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    sq = np.maximum(0.0, 2.0 - 2.0 * (A @ B.T))
    return np.exp(-gamma * sq)


def build_multi_kernel(
    fs: FeatureStore,
    tr_ids: list[str],
    va_ids: list[str],
    emb_specs: list[tuple[str, float, float]],
    add_tags: bool = True,
    meta_weight: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum of weighted RBF kernels over embeddings + linear metadata/tags kernel."""
    Mtr, Mva = fs.structural_meta(tr_ids, va_ids)
    Ktr = meta_weight * (Mtr @ Mtr.T) + 1.0
    Kva = meta_weight * (Mva @ Mtr.T) + 1.0
    for name, gamma, wt in emb_specs:
        if not fs.has_emb(name):
            continue
        Xtr = fs.get_emb(name, tr_ids)
        Xva = fs.get_emb(name, va_ids)
        Ktr += wt * rbf_kernel(Xtr, Xtr, gamma)
        Kva += wt * rbf_kernel(Xva, Xtr, gamma)
    if add_tags:
        Ttr, Tva = fs.tag_qual_matrix(tr_ids, va_ids)
        # Normalize tag linear kernel by feature count so scale matches RBF kernels
        scale = 0.35 / max(1, Ttr.shape[1])
        Ktr += scale * (Ttr @ Ttr.T)
        Kva += scale * (Tva @ Ttr.T)
    return Ktr, Kva


def fit_predict_krr(
    fs: FeatureStore,
    tr_ids: list[str],
    y_tr: np.ndarray,
    va_ids: list[str],
    emb_specs: list[tuple[str, float, float]],
    alpha: float = 0.3,
    add_tags: bool = False,
    binary: bool = False,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    Ktr, Kva = build_multi_kernel(fs, tr_ids, va_ids, emb_specs, add_tags=add_tags)
    target = (y_tr > 1).astype(np.float64) if binary else (y_tr - 1.0) / 4.0
    model = KernelRidge(alpha=alpha, kernel="precomputed")
    model.fit(Ktr, target, sample_weight=sample_weight)
    return model.predict(Kva)


def fit_predict_svr(
    fs: FeatureStore,
    tr_ids: list[str],
    y_tr: np.ndarray,
    va_ids: list[str],
    emb_specs: list[tuple[str, float, float]],
    C: float = 0.6,
    epsilon: float = 0.08,
    add_tags: bool = True,
) -> np.ndarray:
    Ktr, Kva = build_multi_kernel(fs, tr_ids, va_ids, emb_specs, add_tags=add_tags)
    target = (y_tr - 1.0) / 4.0
    return SVR(kernel="precomputed", C=C, epsilon=epsilon).fit(Ktr, target).predict(Kva)


def fit_predict_logit(
    fs: FeatureStore,
    tr_ids: list[str],
    y_tr: np.ndarray,
    va_ids: list[str],
    emb_names: list[str],
    C: float = 0.5,
    add_tags: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Primal 5-Class Multinomial Logistic directly on concatenated L2-normalized embeddings + metadata."""
    Mtr, Mva = fs.structural_meta(tr_ids, va_ids)
    parts_tr, parts_va = [0.65 * Mtr], [0.65 * Mva]
    for name in emb_names:
        if fs.has_emb(name):
            parts_tr.append(fs.get_emb(name, tr_ids))
            parts_va.append(fs.get_emb(name, va_ids))
    if add_tags:
        Ttr, Tva = fs.tag_qual_matrix(tr_ids, va_ids)
        parts_tr.append(0.12 * Ttr)
        parts_va.append(0.12 * Tva)
    Xtr = np.hstack(parts_tr)
    Xva = np.hstack(parts_va)
    clf = LogisticRegression(C=C, max_iter=600, tol=5e-4)
    clf.fit(Xtr, y_tr)
    probs = clf.predict_proba(Xva)
    classes = clf.classes_.astype(np.float64)
    gain = probs @ ((classes - 1.0) / 4.0)
    cls_list = list(clf.classes_)
    p_good = 1.0 - probs[:, cls_list.index(1)] if 1 in cls_list else np.ones(len(Xva), dtype=np.float64)
    return gain, p_good


def fit_predict_enhanced_lexical(
    fs: FeatureStore,
    tr_ids: list[str],
    y_tr: np.ndarray,
    va_ids: list[str],
    alpha: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Enhanced lexical TF-IDF (title + uniform gloss + authors + char) + Track 4 structural interactions."""
    tr_titles = [fs.id_to_row[i]["title"] for i in tr_ids]
    va_titles = [fs.id_to_row[i]["title"] for i in va_ids]
    tr_auth = [fs.id_to_row[i]["authors"] for i in tr_ids]
    va_auth = [fs.id_to_row[i]["authors"] for i in va_ids]

    w_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    a_vec = TfidfVectorizer(tokenizer=author_tokens, token_pattern=None, lowercase=False, min_df=2)

    mats_tr = [w_vec.fit_transform(tr_titles), c_vec.fit_transform(tr_titles), a_vec.fit_transform(tr_auth)]
    mats_va = [w_vec.transform(va_titles), c_vec.transform(va_titles), a_vec.transform(va_auth)]

    if fs.gloss_by_id is not None:
        g_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
        tr_gl = [fs.gloss_by_id.loc[i, "gloss"] for i in tr_ids]
        va_gl = [fs.gloss_by_id.loc[i, "gloss"] for i in va_ids]
        mats_tr.append(0.75 * g_vec.fit_transform(tr_gl))
        mats_va.append(0.75 * g_vec.transform(va_gl))

    Mtr, Mva = fs.structural_meta(tr_ids, va_ids)
    Ttr, Tva = fs.tag_qual_matrix(tr_ids, va_ids)
    mats_tr.extend([sp.csr_matrix(0.5 * Mtr), sp.csr_matrix(0.15 * Ttr)])
    mats_va.extend([sp.csr_matrix(0.5 * Mva), sp.csr_matrix(0.15 * Tva)])

    Xtr = sp.hstack(mats_tr, format="csr")
    Xva = sp.hstack(mats_va, format="csr")

    gain = Ridge(alpha=alpha, solver="lsqr", tol=1e-7).fit(Xtr, (y_tr - 1.0) / 4.0).predict(Xva)
    pgood = LogisticRegression(C=0.6, max_iter=500).fit(Xtr, (y_tr > 1).astype(int)).predict_proba(Xva)[:, 1]
    return gain, pgood


def _knn_features_for_split(
    fs: FeatureStore,
    tr_ids: list[str],
    y_tr: np.ndarray,
    query_ids: list[str],
    emb_names: list[str],
    leave_group_out: bool = False,
) -> np.ndarray:
    """Cosine-weighted local gain & P(y>1) statistics (strictly excluding same duplicate group)."""
    tr_grps = np.array([fs.id_to_row[i]["group"] for i in tr_ids])
    q_grps = np.array([fs.id_to_row[i]["group"] for i in query_ids])
    tr_venues = np.array([fs.id_to_row[i]["venue"] for i in tr_ids])
    q_venues = np.array([fs.id_to_row[i]["venue"] for i in query_ids])
    g_tr = (y_tr - 1.0) / 4.0
    b_tr = (y_tr > 1).astype(np.float64)

    feats = []
    for name in emb_names:
        if not fs.has_emb(name):
            continue
        Xtr = fs.get_emb(name, tr_ids)
        Xq = fs.get_emb(name, query_ids)
        S = Xq @ Xtr.T
        if leave_group_out:
            same_grp = (q_grps[:, None] == tr_grps[None, :])
            S = np.where(same_grp, -1e9, S)
        # Global top-15 soft-weighted
        for k, temp in ((10, 0.07), (25, 0.10)):
            top_ix = np.argpartition(-S, min(k, S.shape[1] - 1), axis=1)[:, :k]
            top_s = np.take_along_axis(S, top_ix, axis=1)
            w = np.exp((top_s - top_s.max(axis=1, keepdims=True)) / temp)
            w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            feats.append((w * g_tr[top_ix]).sum(axis=1))
            feats.append((w * b_tr[top_ix]).sum(axis=1))
        # Within-venue top-12 soft-weighted
        same_v = (q_venues[:, None] == tr_venues[None, :])
        Sv = np.where(same_v, S, -1e9)
        k = 12
        top_ix = np.argpartition(-Sv, min(k, Sv.shape[1] - 1), axis=1)[:, :k]
        top_s = np.take_along_axis(Sv, top_ix, axis=1)
        valid = top_s > -1e5
        safe_s = np.where(valid, top_s, -10.0)
        w = np.where(valid, np.exp((safe_s - safe_s.max(axis=1, keepdims=True)) / 0.08), 0.0)
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        feats.append((w * g_tr[top_ix]).sum(axis=1))
        feats.append((w * b_tr[top_ix]).sum(axis=1))
    return np.column_stack(feats)


def fit_predict_gbdt_interactions(
    fs: FeatureStore,
    tr_ids: list[str],
    y_tr: np.ndarray,
    va_ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Non-linear GBDT over tags + Track 4 qualifiers + Venue interactions + citation velocity + local kNN."""
    Mtr, Mva = fs.structural_meta(tr_ids, va_ids)
    Ttr, Tva = fs.tag_qual_matrix(tr_ids, va_ids)
    knn_embs = [e for e in ("oai3l__tgloss", "oai3l__title", "qwen3e4__title") if fs.has_emb(e)]
    Ktr_f = _knn_features_for_split(fs, tr_ids, y_tr, tr_ids, knn_embs, leave_group_out=True)
    Kva_f = _knn_features_for_split(fs, tr_ids, y_tr, va_ids, knn_embs, leave_group_out=False)

    Xtr = np.hstack([Mtr, Ttr, Ktr_f])
    Xva = np.hstack([Mva, Tva, Kva_f])

    gains, pgoods = [], []
    for seed in (42, 142, 242):
        reg = HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.035, max_depth=4, min_samples_leaf=22,
            l2_regularization=4.0, max_features=0.7, random_state=seed,
        )
        reg.fit(Xtr, (y_tr - 1.0) / 4.0)
        gains.append(reg.predict(Xva))

        clf = HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.035, max_depth=4, min_samples_leaf=22,
            l2_regularization=4.0, max_features=0.7, random_state=seed,
        )
        clf.fit(Xtr, (y_tr > 1).astype(int))
        pgoods.append(clf.predict_proba(Xva)[:, 1])

    return np.mean(gains, axis=0), np.mean(pgoods, axis=0)


def model_registry(fs: FeatureStore) -> dict:
    """Return dictionary of model_name -> callable(tr_ids, y_tr, va_ids) -> (gain, pgood)."""
    base_multi = [
        ("oai3l__title", 1.2, 1.4),
        ("oai3l__instr", 1.2, 0.9),
        ("qwen3e4__title", 1.0, 1.3),
        ("bge__title", 1.0, 0.7),
        ("specter__title", 1.0, 0.5),
    ]
    if fs.has_emb("oai3l__tgloss"):
        base_multi.append(("oai3l__tgloss", 1.2, 1.4))
    if fs.has_emb("oai3l__gloss"):
        base_multi.append(("oai3l__gloss", 1.0, 0.7))

    # Extended GPU embeddings if Kernel 2 outputs have been downloaded
    gpu_specs = [
        ("specter2__title", 1.0, 0.8), ("specter2__tgloss", 1.0, 1.0),
        ("scincl__title", 1.0, 0.8), ("scincl__tgloss", 1.0, 1.0),
        ("bgel__tgloss", 1.0, 0.9), ("e5l__title", 1.0, 0.8), ("e5l__tgloss", 1.0, 0.9),
        ("gtel__title", 1.0, 0.7), ("gtel__tgloss", 1.0, 0.8),
        ("qwen3e4__tgloss", 1.0, 1.3),
    ]
    available_gpu = [s for s in gpu_specs if fs.has_emb(s[0])]

    reg = {
        "oai3l_title_krr": lambda tr, y, va: (
            fit_predict_krr(fs, tr, y, va, [("oai3l__title", 1.2, 1.0)], alpha=0.15, add_tags=False),
            fit_predict_krr(fs, tr, y, va, [("oai3l__title", 1.2, 1.0)], alpha=0.20, add_tags=False, binary=True),
        ),
        "oai3l_tgloss_krr": lambda tr, y, va: (
            fit_predict_krr(fs, tr, y, va, [("oai3l__tgloss", 1.2, 1.0)], alpha=0.15, add_tags=False),
            fit_predict_krr(fs, tr, y, va, [("oai3l__tgloss", 1.2, 1.0)], alpha=0.20, add_tags=False, binary=True),
        ),
        "oai3l_gloss_krr": lambda tr, y, va: (
            fit_predict_krr(fs, tr, y, va, [("oai3l__gloss", 1.0, 1.0)], alpha=0.20, add_tags=False),
            fit_predict_krr(fs, tr, y, va, [("oai3l__gloss", 1.0, 1.0)], alpha=0.25, add_tags=False, binary=True),
        ),
        "qwen3e4_title_krr": lambda tr, y, va: (
            fit_predict_krr(fs, tr, y, va, [("qwen3e4__title", 1.0, 1.0)], alpha=0.18, add_tags=False),
            fit_predict_krr(fs, tr, y, va, [("qwen3e4__title", 1.0, 1.0)], alpha=0.25, add_tags=False, binary=True),
        ),
        "multi_emb_krr": lambda tr, y, va: (
            fit_predict_krr(fs, tr, y, va, base_multi, alpha=0.55, add_tags=True),
            fit_predict_krr(fs, tr, y, va, base_multi, alpha=0.75, add_tags=True, binary=True),
        ),
        "multi_emb_svr": lambda tr, y, va: (
            fit_predict_svr(fs, tr, y, va, base_multi, C=0.45, epsilon=0.06, add_tags=True),
            fit_predict_krr(fs, tr, y, va, base_multi, alpha=0.75, add_tags=True, binary=True),
        ),
        "multi_emb_logit": lambda tr, y, va: fit_predict_logit(
            fs, tr, y, va,
            [e for e in ("oai3l__title", "oai3l__tgloss", "oai3l__instr", "qwen3e4__title", "bge__title", "specter__title") if fs.has_emb(e)],
            C=0.4, add_tags=True,
        ),
        "enhanced_lexical": lambda tr, y, va: fit_predict_enhanced_lexical(fs, tr, y, va, alpha=3.5),
        "gbdt_interactions": lambda tr, y, va: fit_predict_gbdt_interactions(fs, tr, y, va),
    }

    if not fs.has_emb("oai3l__tgloss"):
        reg.pop("oai3l_tgloss_krr", None)
    if not fs.has_emb("oai3l__gloss"):
        reg.pop("oai3l_gloss_krr", None)

    if available_gpu:
        full_multi = base_multi + available_gpu
        reg["multi_emb_gpu_krr"] = lambda tr, y, va: (
            fit_predict_krr(fs, tr, y, va, full_multi, alpha=1.2, add_tags=True),
            fit_predict_krr(fs, tr, y, va, full_multi, alpha=1.5, add_tags=True, binary=True),
        )
        reg["multi_emb_gpu_svr"] = lambda tr, y, va: (
            fit_predict_svr(fs, tr, y, va, full_multi, C=0.35, epsilon=0.06, add_tags=True),
            fit_predict_krr(fs, tr, y, va, full_multi, alpha=1.5, add_tags=True, binary=True),
        )
        reg["multi_emb_gpu_logit"] = lambda tr, y, va: fit_predict_logit(
            fs, tr, y, va,
            [s[0] for s in full_multi],
            C=0.25, add_tags=True,
        )
    return reg


def run_all_classical(run_rep5x5: bool = True, out_name: str = "classical_v1") -> dict:
    tr_df, te_df, _ = build_or_load_splits()
    fs = FeatureStore(tr_df, te_df)
    reg = model_registry(fs)
    dev_base, conf_base, _ = handoff_baseline_dicts()

    ids_tr = tr_df["id"].values
    y_tr_all = tr_df["Label"].values
    non_iclp = (tr_df["venue"].values != "iclp")
    te_ids = te_df["id"].values.tolist()

    saved_handoff: dict[str, dict] = {}
    summary: dict[str, dict] = {}

    for name, fn in reg.items():
        t0 = time.time()
        dev_g, dev_p = {}, {}
        conf_g, conf_p = {}, {}
        # 1. Exact Handoff 6 stages (strictly noICLP training; dev never sees confirmation!)
        for st in ("dev0", "dev1", "dev2", "dev3", "confirmation"):
            tr_ix, va_ix = handoff_stage_indices(tr_df, st, no_iclp=True)
            va_ix_ni = [i for i in va_ix if non_iclp[i]]
            g_pred, p_pred = fn(ids_tr[tr_ix].tolist(), y_tr_all[tr_ix], ids_tr[va_ix_ni].tolist())
            target_g = conf_g if st == "confirmation" else dev_g
            target_p = conf_p if st == "confirmation" else dev_p
            for pid, gv, pv in zip(ids_tr[va_ix_ni], g_pred, p_pred):
                target_g[str(pid)] = float(gv)
                target_p[str(pid)] = float(pv)

        # Full refit on ALL 2,038 non-ICLP rows -> Test.csv
        full_ix, _ = handoff_stage_indices(tr_df, "full", no_iclp=True)
        te_g, te_p = fn(ids_tr[full_ix].tolist(), y_tr_all[full_ix], te_ids)

        # Evaluate gain-only AND two-head (g + 0.5*p) on Handoff
        h_eval_g = evaluate_handoff_oof(tr_df, te_df, dev_g, conf_g, ref_dev_scores=dev_base, ref_conf_scores=conf_base)
        # Blend with Handoff Ridge alpha=50 at w=0.20 for immediate complementarity check
        dev_blend = {k: 0.80 * dev_base[k] + 0.20 * dev_g[k] for k in dev_g}
        conf_blend = {k: 0.80 * conf_base[k] + 0.20 * conf_g[k] for k in conf_g}
        # Standardize per fold before quick check
        dev_blend_z = {}
        for st in ("dev0", "dev1", "dev2", "dev3"):
            st_ids = tr_df.loc[(tr_df["handoff_stage"] == st) & non_iclp, "id"].values
            b_arr = zscore(np.array([dev_base[i] for i in st_ids]))
            m_arr = zscore(np.array([dev_g[i] for i in st_ids]))
            for i, v in zip(st_ids, 0.80 * b_arr + 0.20 * m_arr):
                dev_blend_z[i] = float(v)
        c_ids = tr_df.loc[(tr_df["handoff_stage"] == "confirmation") & non_iclp, "id"].values
        cb_arr = 0.80 * zscore(np.array([conf_base[i] for i in c_ids])) + 0.20 * zscore(np.array([conf_g[i] for i in c_ids]))
        conf_blend_z = {i: float(v) for i, v in zip(c_ids, cb_arr)}
        h_blend = evaluate_handoff_oof(tr_df, te_df, dev_blend_z, conf_blend_z, ref_dev_scores=dev_base, ref_conf_scores=conf_base)

        # 2. Track 0: 5x5 Repeated StratifiedGroupKFold (25 folds on all 2,494 rows, noICLP training)
        rep_res = None
        if run_rep5x5:
            rep_g = np.zeros((len(REP_SEEDS), len(tr_df)), dtype=np.float64)
            rep_p = np.zeros((len(REP_SEEDS), len(tr_df)), dtype=np.float64)
            for r_idx in range(len(REP_SEEDS)):
                fcol = tr_df[f"rep{r_idx}_fold"].values
                for fold in range(5):
                    tr_ix = np.flatnonzero((fcol != fold) & non_iclp)
                    va_ix = np.flatnonzero((fcol == fold) & non_iclp)
                    g_pred, p_pred = fn(ids_tr[tr_ix].tolist(), y_tr_all[tr_ix], ids_tr[va_ix].tolist())
                    rep_g[r_idx, va_ix] = g_pred
                    rep_p[r_idx, va_ix] = p_pred
            rep_res = evaluate_repeated_cv(tr_df, te_df, rep_g, rep_g, keep=0.60)
            rep_res_2h = evaluate_repeated_cv(
                tr_df, te_df,
                np.array([zscore(rep_g[r]) + 0.5 * zscore(rep_p[r]) for r in range(len(REP_SEEDS))]),
                rep_g, keep=0.60,
            )
            rep_res["rep5x5_2head_H"] = rep_res_2h["rep5x5_H"]
            rep_res.pop("fold_hs", None)

        saved_handoff[name] = {
            "dev_gain": dev_g, "dev_pgood": dev_p,
            "conf_gain": conf_g, "conf_pgood": conf_p,
            "test_gain": {pid: float(v) for pid, v in zip(te_ids, te_g)},
            "test_pgood": {pid: float(v) for pid, v in zip(te_ids, te_p)},
        }
        summary[name] = {
            "alone_dev_H": h_eval_g["dev_H"],
            "alone_conf_H": h_eval_g["conf_H"],
            "alone_dev_auc": h_eval_g["dev_auc"],
            "alone_dev_bg_auc": h_eval_g["dev_bg_auc"],
            "alone_dev_rho": h_eval_g["dev_spearman"],
            "blend20_dev_H": h_blend["dev_H"],
            "blend20_conf_H": h_blend["conf_H"],
            "blend20_dev_bg_auc": h_blend["dev_bg_auc"],
            "rep5x5": rep_res,
            "seconds": round(time.time() - t0, 1),
        }
        rep_str = f"5x5_H={rep_res['rep5x5_H']:.5f}±{rep_res['rep5x5_H_se']:.4f} (2h={rep_res['rep5x5_2head_H']:.5f})" if rep_res else ""
        print(
            f"[classical] {name:22s} | alone dev={h_eval_g['dev_H']:.5f} conf={h_eval_g['conf_H']:.5f} bgAUC={h_eval_g['dev_bg_auc']:.4f} | "
            f"+20%Handoff dev={h_blend['dev_H']:.5f} conf={h_blend['conf_H']:.5f} | {rep_str} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    out_path = BOOST_DATA / f"{out_name}_preds.json"
    out_path.write_text(json.dumps(saved_handoff))
    sum_path = BOOST_DATA / f"{out_name}_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"[classical] Saved predictions to {out_path}", flush=True)
    return summary


if __name__ == "__main__":
    run_all_classical(run_rep5x5=True, out_name="classical_v1")
