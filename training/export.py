"""Assemble freshly trained branch scores and build a new submission."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reproduce import build_submission, write_submission
from settings import STACK, SUBMISSION_SHA256
from stack import CPU_FAMILY
from .gpu import JOBS
from .prepare import STAGES, load_rows

CLEAN_BRANCHES = (
    "c12_clean_lexical", "c12_matern_huber_auth_iclp10", "c12_matern_rkhs_ord_auth_iclp10",
    "c12_matern_svr_auth_iclp10", "c12_primal_logit_iclp10", "c12_primal_ord_logit_iclp10",
    "c12_rbf_huber_krr_bal",
)


def read_scores(directory: Path, name: str, stages: pd.Series, test_ids: list[str]):
    oof = pd.read_csv(directory / f"oof_{name}.csv", dtype={"id": str}).set_index("id", verify_integrity=True)
    test = pd.read_csv(directory / f"test_{name}.csv", dtype={"id": str}).set_index("id", verify_integrity=True)
    if set(oof.index) != set(stages.index) or not oof["stage"].reindex(stages.index).equals(stages):
        raise ValueError(f"OOF IDs or stages do not match the locked split for {name}")
    if set(test.index) != set(test_ids):
        raise ValueError(f"Test IDs do not match for {name}")
    gain = test["pred_gain_full"]
    if "pred_gain_bag" in test:
        gain = STACK.full_fit_weight * gain + (1.0 - STACK.full_fit_weight) * test["pred_gain_bag"]
    return oof.loc[stages.index, "pred_gain"].to_numpy(), gain.loc[test_ids].to_numpy()


def read_anchor(directory: Path, stage: str, expected_ids):
    with np.load(directory / f"anchor_{stage}.npz", allow_pickle=False) as cache:
        ids = cache["ids"].tolist()
        gain = cache["gain"]
    if ids != list(expected_ids) or gain.shape != (len(ids),) or not np.isfinite(gain).all():
        raise ValueError(f"Anchor scores or IDs do not match the {stage} split.")
    return dict(zip(ids, gain, strict=True))


def assemble_scores(work: Path) -> dict[str, np.ndarray]:
    train, test = load_rows(work)
    non_iclp = train[train["venue"] != "iclp"]
    oof = pd.concat([
        non_iclp[non_iclp["handoff_stage"] != "confirmation"],
        non_iclp[non_iclp["handoff_stage"] == "confirmation"],
    ]).set_index("id")
    stage = oof["handoff_stage"]
    test_ids = test["id"].tolist()
    anchor_oof = {}
    for name in STAGES[:-1]:
        anchor_oof.update(read_anchor(work / "handoff", name, train.loc[train["handoff_stage"] == name, "id"]))
    anchor_test = read_anchor(work / "handoff", "full", test_ids)
    branches = {}
    families = {}
    cpu = json.loads((work / "clean_cpu.json").read_text())
    for name in CLEAN_BRANCHES:
        rows = cpu[name]
        branch = f"B_{name}"
        families[branch] = CPU_FAMILY
        branches[branch] = (
            [rows["dev_gain" if split != "confirmation" else "conf_gain"][pid] for pid, split in stage.items()],
            [rows["test_gain"][pid] for pid in test_ids],
        )
    for kernel, job in JOBS.items():
        for tag in job.tags:
            branch = f"{job.prefix}{tag}"
            families[branch] = job.family(tag)
            branches[branch] = read_scores(work / "gpu" / kernel, tag, stage, test_ids)

    columns = sorted(branches)
    oof_gain = np.column_stack([branches[name][0] for name in columns])
    test_gain = np.column_stack([branches[name][1] for name in columns])
    if not np.isfinite(oof_gain).all() or not np.isfinite(test_gain).all():
        raise ValueError("The trained model scores contain non-finite values.")
    return dict(
        branches=np.array(columns), families=np.array([families[name] for name in columns]),
        oof_ids=np.asarray(oof.index, dtype=str), oof_groups=np.asarray(oof["group"], dtype=str),
        oof_gain=oof_gain, test_ids=np.array(test_ids), test_gain=test_gain,
        oof_anchor=np.array([anchor_oof[pid] for pid in oof.index]),
        test_anchor=np.array([anchor_test[pid] for pid in test_ids]),
    )


def export(archive: Path, work: Path, output: Path, *, require_exact: bool = False) -> None:
    cache = work / "trained_scores.npz"
    np.savez_compressed(cache, **assemble_scores(work))
    content = build_submission(archive, cache, verify=False)
    digest = hashlib.sha256(content).hexdigest()
    matches_reference = digest == SUBMISSION_SHA256
    if require_exact and not matches_reference:
        raise ValueError(f"The retrained CSV differs from the reference (SHA-256: {digest}). Scores saved to {cache}.")
    write_submission(output, content)
    print(f"Saved {output}\nSHA-256: {digest}")
    status = "Matches the reference submission exactly." if matches_reference else "Differs from the reference submission."
    print(status)
