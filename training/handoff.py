"""Train the eight-branch nested ridge anchor used by Minimax."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from batchrec import design, encoder
from freshrec import features
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from settings import ANCHOR_RIDGE_PENALTY
from .gpu import require_cuda
from .prepare import STAGES, load_rows

SETFIT_HEAD_PENALTIES = {"minilm_all": 0.1, "minilm_noiclp": 1.0, "bge_noiclp": 0.1, "e5_noiclp": 10.0}
FROZEN_HEAD_PENALTY = 10.0
INNER_FOLDS = 3


def ids(rows):
    return [row["id"] for row in rows]


def without_labels(rows):
    return [{key: value for key, value in row.items() if key != "Label"} for row in rows]


def require_disjoint_groups(training, query):
    if {row["group"] for row in training} & {row["group"] for row in query}:
        raise ValueError("A paper group appears in both training and prediction.")


def fit_head(rows, train_vectors, query_vectors, penalty):
    model = LogisticRegression(C=penalty, solver="lbfgs", max_iter=2000, tol=1e-7, random_state=42)
    labels = [int(row["Label"]) for row in rows]
    model.fit(np.asarray(train_vectors, dtype=np.float64, order="C"), labels)
    if max(model.n_iter_) >= 2000:
        raise ValueError("An anchor branch logistic head did not converge.")
    probabilities = model.predict_proba(np.asarray(query_vectors, dtype=np.float64, order="C"))
    return np.clip(probabilities @ ((model.classes_ - 1) / 4.0), 0, 1)


def frozen_vectors(rows, directory: Path):
    from sentence_transformers import SentenceTransformer
    import torch

    position = {pid: index for index, pid in enumerate(ids(rows))}
    vectors = {}
    for name, profile in design.FROZEN.items():
        path = directory / f"frozen_{name}.npz"
        if not path.is_file():
            print(f"Anchor: extracting frozen {name} embeddings", flush=True)
            torch.set_num_threads(1)
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            model = SentenceTransformer(
                profile["model"], revision=profile["revision"], device="cuda",
                model_kwargs={"attn_implementation": "eager"},
            )
            model.max_seq_length = profile["max_length"]
            model.eval()
            encoded = model.encode(
                encoder.texts(rows, profile), batch_size=32, normalize_embeddings=True,
                show_progress_bar=False, convert_to_numpy=True,
            )
            np.savez_compressed(path, ids=np.array(ids(rows)), vectors=encoded)
            del model
            torch.cuda.empty_cache()
        with np.load(path, allow_pickle=False) as cache:
            if cache["ids"].tolist() != ids(rows):
                raise ValueError(f"Frozen vector IDs do not match: {path}")
            vectors[name] = cache["vectors"].astype(float)
    return position, vectors


def setfit_scores(directory, unit, profile, training, query, batches, seed):
    cache_path = directory / f"{unit}-{profile}.npz"
    query_key = "test" if len(batches) == 1 else "validation"
    if not cache_path.is_file():
        print(f"Anchor: training {unit} / {profile}", flush=True)
        with TemporaryDirectory(prefix=f"{unit}-{profile}-", dir=directory) as temporary:
            output = Path(temporary) / profile
            encoder.train(training, batches, seed, output, profile)
            (output / "embeddings.npz").replace(cache_path)
    with np.load(cache_path, allow_pickle=False) as cache:
        if cache["training_ids"].tolist() != ids(training) or cache[f"{query_key}_ids"].tolist() != ids(query):
            raise ValueError(f"SetFit vector IDs do not match: {cache_path}")
        return fit_head(training, cache["training"], cache[query_key], SETFIT_HEAD_PENALTIES[profile])


def branch_scores(directory, unit, training, query, batches, seed, frozen):
    require_disjoint_groups(training, query)
    _, _, (lexical,) = features.fit(training, [query])
    scores = [lexical]
    for profile, spec in design.PROFILES.items():
        rows = [row for row in training if row["venue"] != "iclp"] if spec["noICLP"] else training
        scores.append(setfit_scores(directory, unit, profile, rows, query, batches, seed))
    positions, vectors = frozen
    train_indices = [positions[pid] for pid in ids(training)]
    query_indices = [positions[pid] for pid in ids(query)]
    for matrix in vectors.values():
        scores.append(fit_head(training, matrix[train_indices], matrix[query_indices], FROZEN_HEAD_PENALTY))
    return np.column_stack(scores)


def outer_split(rows, test, stage):
    if stage == "full":
        return rows, test
    training = [row for row in rows if row["handoff_stage"] not in (stage, "confirmation")]
    return training, [row for row in rows if row["handoff_stage"] == stage]


def inner_splits(rows, seed):
    splitter = StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=seed)
    strata = [f"{row['venue']}_{row['Label']}" for row in rows]
    groups = [row["group"] for row in rows]
    for train, validation in splitter.split(np.zeros(len(rows)), strata, groups):
        yield [rows[index] for index in train], [
            rows[index] for index in validation if rows[index]["venue"] != "iclp"
        ]


def fit_anchor(directory, index, stage, training, query, test, frozen):
    meta_rows = [row for row in training if row["venue"] != "iclp"]
    positions = {pid: row_index for row_index, pid in enumerate(ids(meta_rows))}
    meta_scores = np.full((len(meta_rows), len(design.BRANCHES)), np.nan)
    for fold, (inner_train, inner_validation) in enumerate(inner_splits(training, seed=51000 + index)):
        inner_query = without_labels(inner_validation)
        meta_scores[[positions[pid] for pid in ids(inner_query)]] = branch_scores(
            directory, f"{stage}-inner{fold}", inner_train, inner_query, [inner_query],
            61000 + 10 * index + fold, frozen,
        )
    batches = [query] if stage == "full" else [query, test]
    query_scores = branch_scores(directory, f"{stage}-outer", training, query, batches, 42000 + index, frozen)
    if not np.isfinite(meta_scores).all() or not np.isfinite(query_scores).all():
        raise ValueError(f"Incomplete anchor scores for {stage}.")
    scaler = StandardScaler().fit(meta_scores)
    model = Ridge(alpha=ANCHOR_RIDGE_PENALTY, solver="cholesky")
    model.fit(scaler.transform(meta_scores), np.array([(int(row["Label"]) - 1) / 4 for row in meta_rows]))
    return model.predict(scaler.transform(query_scores))


def train_handoff(work: Path) -> None:
    require_cuda()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    train_frame, test_frame = load_rows(work)
    train, test = train_frame.to_dict("records"), test_frame.to_dict("records")
    directory = work / "handoff"
    directory.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        frozen = frozen_vectors(without_labels(train + test), directory)
        for index, stage in enumerate(STAGES):
            training, query = outer_split(train, test, stage)
            predictions = fit_anchor(directory, index, stage, training, without_labels(query), test, frozen)
            np.savez_compressed(directory / f"anchor_{stage}.npz", ids=np.array(ids(query)), gain=predictions)
