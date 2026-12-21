"""Clean-9 Pure-Title + Split Sub-Venue + Exact LOO-Huber Multi-Bandwidth KRR + Primal 5-Class Logistic + SVR.

Integrates verified breakthroughs:
  1. Clean-9 Pure-Title embeddings ONLY (no [VENUE YEAR] prefix, no synthetic gloss in frozen embeddings):
     oai3l__title, oai3l__instr, oai3s__title, specter2__title, scincl__title,
     e5l__title, bge__title, qwen3e06__title, qwen3e4__title.
  2. Explicit Split Sub-Venue metadata:
     - cav_cavs2020 (10.1109/cavs51000.2020: meanY=3.88, P>1=0.92) vs cav_cavs2019 (10.1109/cavs.2019: meanY=1.94, P>1=0.39)
     - eptcs (10.4204/eptcs), ceur (ceur-ws), kr_kr4hc (10.1007/978-3-030-37446-4 / 978-3-319-55014-5),
       lpnmr_2022 (meanY=3.97, P>1=0.97), lpnmr_2024, kr_ijcai, lics_ieee, lics_acm, cav_springer
     - S2 `Mathematics` field of study, within-venue age-normalized citation velocity `cite_z`,
       `has_question`, `is_proc`, `is_ext_abs`, `CAV x (NN, ML, XAI)`, `KR x complexity`.
  3. Multi-Bandwidth RBF Kernel: 0.5 * RBF(0.6*gamma) + 0.5 * RBF(1.6*gamma).
  4. Exact analytical LOO-Huber outlier downweighting (delta=0.45) strictly inside train folds!
  5. Primal 5-Class Multinomial Logistic directly on concatenated L2-normalized Clean-9 embeddings (fixing Gram-scaling bug).
  6. 100%-pure FM_STRICT front-matter detector (72/72 = 100% Label==1 in train; catches Test id=1032 'Introduction.').
"""
from __future__ import annotations

import json
import re
import time
import unicodedata

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from boost.classical import (
    COLON_TOOL_RE,
    COMPETITION_RE,
    COMPLEXITY_RE,
    EXT_ABSTRACT_RE,
    INVITED_RE,
    PLAIN_ABSTRACT_RE,
    PROCEEDINGS_RE,
    SHORT_PAPER_RE,
    FeatureStore,
    author_tokens,
    rbf_kernel,
)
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

CLEAN9_SPECS = [
    ("oai3l__title", 1.15, 1.35),
    ("oai3l__instr", 1.15, 0.90),
    ("oai3s__title", 1.15, 0.70),
    ("specter2__title", 1.00, 1.25),
    ("scincl__title", 1.00, 1.00),
    ("e5l__title", 1.00, 1.00),
    ("bge__title", 1.00, 0.85),
    ("qwen3e06__title", 1.00, 1.05),
    ("qwen3e4__title", 1.00, 0.95),
]

FM_STRICT_RE = re.compile(
    r"^(?:proceedings|joint proceedings|preface|foreword|editorial|introduction|table of contents|"
    r"author index|program committee|list of reviewers|front matter|back matter|title page|"
    r"welcome message|message from|in memoriam|erratum|corrigendum)\b|"
    r"\b(?:proceedings of the|conference proceedings|workshop proceedings)\b|"
    r"\b\d+(?:st|nd|rd|th)\s+(?:international\s+)?(?:conference|symposium|workshop)\b.*\b\d{4}\b",
    re.I,
)


def is_fm_strict(title: str) -> bool:
    return bool(FM_STRICT_RE.search(str(title)))


def split_sub_venue(row: dict) -> str:
    """Explicit split sub-venue tag derived strictly from public (venue, year, doi)."""
    v = str(row["venue"]).lower()
    yr = int(row["year_int"])
    doi = str(row["doi"]).lower().strip()

    if "10.1109/cavs51000.2020" in doi:
        return "cav_cavs2020"
    if "10.1109/cavs.2019" in doi:
        return "cav_cavs2019"
    if "10.1109/cavs" in doi:
        return "cav_cavs_other"
    if "10.4204/eptcs" in doi:
        return "eptcs"
    if "ceur-ws" in doi:
        return "ceur"
    if "10.1007/978-3-030-37446-4" in doi or "10.1007/978-3-319-55014-5" in doi:
        return "kr_kr4hc"
    if v == "cav" and "10.1007/978-3-030-28423-7" in doi:
        return "cav_saiv"
    if v == "lpnmr" and yr == 2022:
        return "lpnmr_2022"
    if v == "lpnmr" and yr == 2024:
        return "lpnmr_2024"
    if v == "kr" and "10.24963/kr" in doi:
        return "kr_ijcai"
    if v == "lics" and "10.1109/lics" in doi:
        return "lics_ieee"
    if v == "lics" and "10.1145/" in doi:
        return "lics_acm"
    if v == "cav" and "10.1007/978" in doi:
        return "cav_springer"
    if "semanticscholar" in doi:
        return f"{v}_s2"
    return f"{v}_other"


def _norm_person_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    return " ".join(re.sub(r"[^a-z\s]", " ", s).split())


def load_s2_extra() -> tuple[dict[str, dict], dict[str, list[str]]]:
    """Load label-free S2 metadata (Mathematics, cites, refCount) and canonical union_id+csv author tokens."""
    p = ROOT / "data" / "external" / "s2.jsonl"
    oa_p = ROOT / "data" / "external" / "abstracts_openalex_v1" / "abstracts.jsonl"
    out: dict[str, dict] = {}
    s2_authors: dict[str, list] = {}
    if p.exists():
        with open(p) as f:
            for line in f:
                d = json.loads(line)
                pid = str(d["id"])
                fields = [str(x.get("category", "")).lower() for x in (d.get("s2FieldsOfStudy") or []) if isinstance(x, dict)]
                out[pid] = {
                    "is_math": float("mathematics" in fields),
                    "is_eng": float("engineering" in fields),
                    "is_med": float("medicine" in fields),
                    "cites": d.get("citationCount"),
                    "ref_count": d.get("referenceCount"),
                    "inf_cites": d.get("influentialCitationCount"),
                }
                s2_authors[pid] = d.get("authors") or []

    oa_authors: dict[str, list[str]] = {}
    if oa_p.exists():
        with open(oa_p) as f:
            for line in f:
                d = json.loads(line)
                if d.get("status") == "accepted" and d.get("source_authors"):
                    oa_authors[str(d["id"])] = [str(a) for a in d["source_authors"] if str(a).strip()]

    # Label-free global unambiguous name -> canonical s2_authorId map (strictly 1-to-1)
    name_to_ids: dict[str, set[str]] = {}
    for lst in s2_authors.values():
        for a in lst:
            if isinstance(a, dict) and a.get("authorId") and a.get("name"):
                nn = _norm_person_name(a["name"])
                if nn:
                    name_to_ids.setdefault(nn, set()).add(str(a["authorId"]))
    unambig_map = {k: next(iter(v)) for k, v in name_to_ids.items() if len(v) == 1}

    ext_author_toks: dict[str, list[str]] = {}
    for pid in set(s2_authors) | set(oa_authors):
        toks = set()
        for a in s2_authors.get(pid, []):
            if isinstance(a, dict):
                aid = a.get("authorId")
                nm = _norm_person_name(a.get("name", ""))
                if aid:
                    toks.add(f"s2id:{aid}")
                elif nm:
                    toks.add(f"s2id:{unambig_map[nm]}" if nm in unambig_map else f"nm:{nm}")
        for raw in oa_authors.get(pid, []):
            nm = _norm_person_name(raw)
            if nm:
                toks.add(f"s2id:{unambig_map[nm]}" if nm in unambig_map else f"nm:{nm}")
        ext_author_toks[pid] = sorted(toks)
    return out, ext_author_toks, unambig_map


class CleanFeatureStore(FeatureStore):
    def __init__(self, train_df: pd.DataFrame, test_df: pd.DataFrame):
        super().__init__(train_df, test_df)
        self.s2_extra, self._ext_author_toks, self._unambig_author_map = load_s2_extra()

    def union_author_tokens(self, pid: str) -> list[str]:
        """Canonical union_id+csv author tokens (s2_authorId + unambiguous name->ID + OA source_authors + CSV)."""
        toks = set(self._ext_author_toks.get(str(pid), []))
        csv_a = self.id_to_row[str(pid)]["authors"]
        for raw in author_tokens(csv_a):
            toks.add(f"csv:{raw}")
            nm = _norm_person_name(raw)
            if nm in self._unambig_author_map:
                toks.add(f"s2id:{self._unambig_author_map[nm]}")
        return sorted(toks)

    def rich_split_meta(self, tr_ids: list[str], va_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

        def cats(ids):
            return [[self.id_to_row[i]["venue"], split_sub_venue(self.id_to_row[i])] for i in ids]

        tr_cat = ohe.fit_transform(cats(tr_ids))
        va_cat = ohe.transform(cats(va_ids))

        # Fit within-venue mean/std strictly on tr_ids for cite_rate, log_cites, and log_refCount
        def fit_wv_stats(val_fn):
            by_v: dict[str, list[float]] = {}
            for i in tr_ids:
                val = val_fn(i)
                if val is not None:
                    by_v.setdefault(self.id_to_row[i]["venue"], []).append(val)
            vs = {v: (float(np.mean(xs)), max(float(np.std(xs)), 0.25)) for v, xs in by_v.items() if xs}
            ga = [x for xs in by_v.values() for x in xs]
            g = (float(np.mean(ga)), max(float(np.std(ga)), 0.25)) if ga else (0.0, 1.0)
            return vs, g

        def _cite_rate_opt(i):
            cr, miss = self._raw_cite_rate(i)
            return None if miss else cr

        def _log_cites_opt(i):
            c = self.s2_extra.get(i, {}).get("cites")
            return None if c is None else float(np.log1p(max(0.0, float(c))))

        def _log_refs_opt(i):
            rc = self.s2_extra.get(i, {}).get("ref_count")
            return None if rc is None else float(np.log1p(max(0.0, float(rc))))

        cr_vs, cr_g = fit_wv_stats(_cite_rate_opt)
        lc_vs, lc_g = fit_wv_stats(_log_cites_opt)
        lr_vs, lr_g = fit_wv_stats(_log_refs_opt)

        def _wv_z(i, val_fn, vs, g):
            val = val_fn(i)
            if val is None:
                return 0.0
            mu, sd = vs.get(self.id_to_row[i]["venue"], g)
            return float(np.clip((val - mu) / sd, -2.5, 2.5))

        def split_feats(ids):
            cont_rows = []
            bin_rows = []
            for i in ids:
                r = self.id_to_row[i]
                title = str(r["title"])
                v = r["venue"]
                n_auth = len(author_tokens(r["authors"]))
                yr = (min(max(int(r["year_int"]), 2016), 2025) - 2020.0) / 5.0
                cite_z = _wv_z(i, _cite_rate_opt, cr_vs, cr_g)
                log_cites_z = _wv_z(i, _log_cites_opt, lc_vs, lc_g)
                log_refs_z = _wv_z(i, _log_refs_opt, lr_vs, lr_g)
                s2e = self.s2_extra.get(i, {})
                is_math = float(s2e.get("is_math", 0.0))

                nn = float(self.tags_by_id.loc[i, "neural_networks"]) if i in self.tags_by_id.index else 0.0
                ml = float(self.tags_by_id.loc[i, "machine_learning"]) if i in self.tags_by_id.index else 0.0
                xai = float(self.tags_by_id.loc[i, "explainability"]) if i in self.tags_by_id.index else 0.0
                is_cav = float(v == "cav")
                is_kr = float(v == "kr")
                is_comp = float(bool(COMPLEXITY_RE.search(title)))
                lics_nonascii = float(v == "lics" and any(ord(c) > 127 for c in title))

                cont_rows.append([
                    yr,
                    np.log1p(n_auth),
                    np.log1p(len(title.split())),
                    cite_z,
                    log_cites_z,
                    log_refs_z,
                ])
                # NEVER StandardScaler binary/sparse flags before M @ M.T (avoids +10..21 kernel explosions!)
                bin_rows.append([
                    float(n_auth == 0),
                    float(is_fm_strict(title)),
                    float(bool(PROCEEDINGS_RE.search(title))),
                    float(bool(EXT_ABSTRACT_RE.search(title))),
                    float(bool(PLAIN_ABSTRACT_RE.search(title))),
                    float(bool(INVITED_RE.search(title))),
                    float(bool(SHORT_PAPER_RE.search(title))),
                    float(bool(COMPETITION_RE.search(title))),
                    lics_nonascii,
                    float("?" in title),
                    float(bool(COLON_TOOL_RE.search(title))),
                    is_comp,
                    is_math,
                    is_cav * np.clip(nn / 3.0, 0.0, 1.0),
                    is_cav * np.clip(ml / 3.0, 0.0, 1.0),
                    is_cav * np.clip(xai / 3.0, 0.0, 1.0),
                    is_kr * is_comp,
                ])
            return np.asarray(cont_rows, dtype=np.float64), np.asarray(bin_rows, dtype=np.float64)

        tr_cont_raw, tr_bin = split_feats(tr_ids)
        va_cont_raw, va_bin = split_feats(va_ids)
        sc = StandardScaler().fit(tr_cont_raw)
        tr_cont = np.clip(sc.transform(tr_cont_raw), -2.5, 2.5)
        va_cont = np.clip(sc.transform(va_cont_raw), -2.5, 2.5)
        return (
            np.hstack([tr_cat, 0.25 * tr_cont, 0.52 * tr_bin]),
            np.hstack([va_cat, 0.25 * va_cont, 0.52 * va_bin]),
        )


def multi_bw_rbf(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    sq = np.maximum(0.0, 2.0 - 2.0 * (A @ B.T))
    return 0.5 * np.exp(-0.6 * gamma * sq) + 0.5 * np.exp(-1.6 * gamma * sq)


def build_clean9_kernel(
    fs: CleanFeatureStore,
    tr_ids: list[str],
    va_ids: list[str],
    specs: list[tuple[str, float, float]] = CLEAN9_SPECS,
    multi_bw: bool = True,
    add_tags: bool = True,
    meta_weight: float = 0.70,
) -> tuple[np.ndarray, np.ndarray]:
    Mtr, Mva = fs.rich_split_meta(tr_ids, va_ids)
    Ktr = meta_weight * (Mtr @ Mtr.T) + 1.0
    Kva = meta_weight * (Mva @ Mtr.T) + 1.0
    kfn = multi_bw_rbf if multi_bw else rbf_kernel
    for name, gamma, wt in specs:
        if not fs.has_emb(name):
            continue
        Xtr = fs.get_emb(name, tr_ids)
        Xva = fs.get_emb(name, va_ids)
        Ktr += wt * kfn(Xtr, Xtr, gamma)
        Kva += wt * kfn(Xva, Xtr, gamma)
    if add_tags:
        Ttr, Tva = fs.tag_qual_matrix(tr_ids, va_ids)
        scale = 0.30 / max(1, Ttr.shape[1])
        Ktr += scale * (Ttr @ Ttr.T)
        Kva += scale * (Tva @ Ttr.T)
    return Ktr, Kva


def fit_loo_huber_krr(
    Ktr: np.ndarray,
    Kva: np.ndarray,
    y_target: np.ndarray,
    alpha: float = 0.85,
    delta: float = 0.45,
    base_weight: np.ndarray | None = None,
    n_iter: int = 2,
) -> np.ndarray:
    """Analytical exact LOO-Huber outlier downweighting strictly inside train fold!"""
    n = len(y_target)
    w = np.ones(n, dtype=np.float64) if base_weight is None else base_weight.astype(np.float64).copy()
    for _ in range(n_iter):
        # Solve weighted KRR: (K + alpha * diag(1/w)) c = y
        inv_w = 1.0 / np.maximum(w, 1e-6)
        A = Ktr + alpha * np.diag(inv_w)
        A_inv = np.linalg.inv(A)
        c = A_inv @ y_target
        # Exact leave-one-out residual r_loo_i = c_i / (A_inv)_{ii}
        r_loo = np.abs(c / np.maximum(np.diag(A_inv), 1e-12))
        huber_w = np.where(r_loo <= delta, 1.0, delta / np.maximum(r_loo, 1e-12))
        w = (huber_w if base_weight is None else base_weight * huber_w)

    inv_w = 1.0 / np.maximum(w, 1e-6)
    c_final = np.linalg.solve(Ktr + alpha * np.diag(inv_w), y_target)
    return Kva @ c_final


def fit_primal_clean9_logit(
    fs: CleanFeatureStore,
    tr_ids: list[str],
    y_tr: np.ndarray,
    va_ids: list[str],
    C: float = 0.35,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Primal 5-Class Multinomial Logistic directly on concatenated L2-normalized Clean-9 embeddings + split meta."""
    Mtr, Mva = fs.rich_split_meta(tr_ids, va_ids)
    parts_tr, parts_va = [0.65 * Mtr], [0.65 * Mva]
    for name, _, wt in CLEAN9_SPECS:
        if fs.has_emb(name):
            s = np.sqrt(wt)
            parts_tr.append(s * fs.get_emb(name, tr_ids))
            parts_va.append(s * fs.get_emb(name, va_ids))
    Ttr, Tva = fs.tag_qual_matrix(tr_ids, va_ids)
    parts_tr.append(0.12 * Ttr)
    parts_va.append(0.12 * Tva)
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


def fit_clean9_ridge_primal(
    fs: CleanFeatureStore,
    tr_ids: list[str],
    y_tr: np.ndarray,
    va_ids: list[str],
    alpha: float = 18.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast Primal Ridge on Clean-9 embeddings + split meta (linear complement to RBF KRR)."""
    Mtr, Mva = fs.rich_split_meta(tr_ids, va_ids)
    parts_tr, parts_va = [0.65 * Mtr], [0.65 * Mva]
    for name, _, wt in CLEAN9_SPECS:
        if fs.has_emb(name):
            s = np.sqrt(wt)
            parts_tr.append(s * fs.get_emb(name, tr_ids))
            parts_va.append(s * fs.get_emb(name, va_ids))
    Ttr, Tva = fs.tag_qual_matrix(tr_ids, va_ids)
    parts_tr.append(0.12 * Ttr)
    parts_va.append(0.12 * Tva)
    Xtr = np.hstack(parts_tr)
    Xva = np.hstack(parts_va)
    g = Ridge(alpha=alpha).fit(Xtr, (y_tr - 1.0) / 4.0).predict(Xva)
    p = Ridge(alpha=alpha * 1.2).fit(Xtr, (y_tr > 1).astype(np.float64)).predict(Xva)
    return g, p


def run_clean_cpu(run_rep5x5: bool = True) -> dict:
    tr_df, te_df, _ = build_or_load_splits()
    fs = CleanFeatureStore(tr_df, te_df)
    dev_base, conf_base, _ = handoff_baseline_dicts()

    ids_tr = tr_df["id"].values
    y_tr_all = tr_df["Label"].values
    venues_tr = tr_df["venue"].values
    non_iclp = (venues_tr != "iclp")
    te_ids = te_df["id"].values.tolist()

    # Check all Clean-9 embeddings present
    present = [s[0] for s in CLEAN9_SPECS if fs.has_emb(s[0])]
    print(f"[clean_cpu] Clean-9 embeddings available ({len(present)}/9): {present}", flush=True)

    def make_krr_huber(alpha=0.85, delta=0.45, w_iclp=0.0, add_tags=True):
        def fn(tr_ix, va_ids):
            tr_ids = ids_tr[tr_ix].tolist()
            y_tr = y_tr_all[tr_ix]
            sw = np.where(venues_tr[tr_ix] == "iclp", w_iclp, 1.0) if w_iclp > 0 else None
            Ktr, Kva = build_clean9_kernel(fs, tr_ids, va_ids, multi_bw=True, add_tags=add_tags)
            g = fit_loo_huber_krr(Ktr, Kva, (y_tr - 1.0) / 4.0, alpha=alpha, delta=delta, base_weight=sw)
            p = fit_loo_huber_krr(Ktr, Kva, (y_tr > 1).astype(np.float64), alpha=alpha * 1.25, delta=0.60, base_weight=sw)
            return g, p
        return fn

    def make_svr(C=0.40, eps=0.06, add_tags=True):
        def fn(tr_ix, va_ids):
            tr_ids = ids_tr[tr_ix].tolist()
            y_tr = y_tr_all[tr_ix]
            Ktr, Kva = build_clean9_kernel(fs, tr_ids, va_ids, multi_bw=True, add_tags=add_tags)
            g = SVR(kernel="precomputed", C=C, epsilon=eps).fit(Ktr, (y_tr - 1.0) / 4.0).predict(Kva)
            p = fit_loo_huber_krr(Ktr, Kva, (y_tr > 1).astype(np.float64), alpha=1.05, delta=0.60)
            return g, p
        return fn

    def make_logit(C=0.35, w_iclp=0.0):
        def fn(tr_ix, va_ids):
            tr_ids = ids_tr[tr_ix].tolist()
            y_tr = y_tr_all[tr_ix]
            sw = np.where(venues_tr[tr_ix] == "iclp", w_iclp, 1.0) if w_iclp > 0 else None
            return fit_primal_clean9_logit(fs, tr_ids, y_tr, va_ids, C=C, sample_weight=sw)
        return fn

    def make_ridge(alpha=18.0):
        def fn(tr_ix, va_ids):
            return fit_clean9_ridge_primal(fs, ids_tr[tr_ix].tolist(), y_tr_all[tr_ix], va_ids, alpha=alpha)
        return fn

    # Register clean CPU models (both noICLP and gentle w_iclp=0.10 variant!)
    models = {
        "clean9_huber_krr": (make_krr_huber(alpha=0.85, delta=0.45, w_iclp=0.0, add_tags=True), True),
        "clean9_huber_krr_notags": (make_krr_huber(alpha=0.80, delta=0.45, w_iclp=0.0, add_tags=False), True),
        "clean9_huber_krr_iclp10": (make_krr_huber(alpha=0.90, delta=0.45, w_iclp=0.10, add_tags=True), False),
        "clean9_mbw_svr": (make_svr(C=0.40, eps=0.06, add_tags=True), True),
        "clean9_primal_logit": (make_logit(C=0.35, w_iclp=0.0), True),
        "clean9_primal_logit_iclp10": (make_logit(C=0.35, w_iclp=0.10), False),
        "clean9_primal_ridge": (make_ridge(alpha=18.0), True),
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

        ev = evaluate_handoff_oof(tr_df, te_df, dev_g, conf_g, ref_dev_scores=dev_base, ref_conf_scores=conf_base)
        # Also evaluate with two-head select = g + 0.25*p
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

        # Quick 5x5 Repeated SGKF (skip primal_logit if slow? Actually check speed — Primal Logistic on 2000x9000 takes ~4s/fold -> ~100s)
        rep_res = None
        if run_rep5x5 and "logit" not in name:
            rep_g = np.zeros((len(REP_SEEDS), len(tr_df)))
            rep_p = np.zeros((len(REP_SEEDS), len(tr_df)))
            for r_idx in range(len(REP_SEEDS)):
                fcol = tr_df[f"rep{r_idx}_fold"].values
                for fold in range(5):
                    tr_ix = np.flatnonzero((fcol != fold) & (non_iclp if no_iclp else True))
                    va_ix = np.flatnonzero((fcol == fold) & non_iclp)
                    gp, pp = fn(tr_ix, ids_tr[va_ix].tolist())
                    rep_g[r_idx, va_ix] = gp
                    rep_p[r_idx, va_ix] = pp
            rep_res = evaluate_repeated_cv(tr_df, te_df, rep_g, rep_g, keep=0.60)
            rep_res.pop("fold_hs", None)

        saved[name] = {
            "dev_gain": dev_g, "dev_pgood": dev_p,
            "conf_gain": conf_g, "conf_pgood": conf_p,
            "test_gain": {pid: float(v) for pid, v in zip(te_ids, te_g)},
            "test_pgood": {pid: float(v) for pid, v in zip(te_ids, te_p)},
        }
        summary[name] = {
            "dev_H": ev["dev_H"], "conf_H": ev["conf_H"], "all5_H": ev["all5_H"],
            "dev_auc": ev["dev_auc"], "dev_bg_auc": ev["dev_bg_auc"], "dev_tmix": ev["dev_test_mix_H"],
            "dev_2h_H": ev2["dev_H"], "conf_2h_H": ev2["conf_H"], "all5_2h_H": ev2["all5_H"],
            "rep5x5": rep_res, "seconds": round(time.time() - t0, 1),
        }
        rstr = f"5x5={rep_res['rep5x5_H']:.5f}±{rep_res['rep5x5_H_se']:.4f}" if rep_res else "5x5=skip"
        print(
            f"[clean_cpu] {name:26s} | dev={ev['dev_H']:.5f} (2h={ev2['dev_H']:.5f}) "
            f"conf={ev['conf_H']:.5f} (2h={ev2['conf_H']:.5f}) all5={ev['all5_H']:.5f} "
            f"AUC={ev['dev_auc']:.4f} bgAUC={ev['dev_bg_auc']:.4f} tmix={ev['dev_test_mix_H']:.5f} | {rstr} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    out_path = BOOST_DATA / "clean_cpu_v1_preds.json"
    out_path.write_text(json.dumps(saved))
    (BOOST_DATA / "clean_cpu_v1_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[clean_cpu] Saved {out_path}", flush=True)
    return summary


if __name__ == "__main__":
    run_clean_cpu(run_rep5x5=True)
