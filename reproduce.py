"""Recreate the reference submission on CPU."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from competition import read_competition
from settings import ARCHIVE, ROOT, SCORE_CACHE, SUBMISSION_SHA256
from stack import priorities


def build_submission(archive: Path, score_cache: Path = SCORE_CACHE, *, verify: bool = True) -> bytes:
    labels, competition_test_ids, front_matter, sample_ids = read_competition(archive)
    with np.load(score_cache, allow_pickle=False) as cache:
        oof_ids = cache["oof_ids"].tolist()
        test_ids = cache["test_ids"].tolist()
        branches = cache["branches"].tolist()
        families = cache["families"].tolist()
        groups = cache["oof_groups"].tolist()
        oof_anchor = cache["oof_anchor"]
        test_anchor = cache["test_anchor"]
        # Use the same memory layout as the reference fit for stable rounding.
        oof_gain = np.asfortranarray(cache["oof_gain"])
        test_gain = np.asfortranarray(cache["test_gain"])

    if len(oof_ids) != len(labels) or set(oof_ids) != labels.keys():
        raise ValueError("The training scores do not match the competition labels.")
    if len(test_ids) != len(competition_test_ids) or set(test_ids) != competition_test_ids:
        raise ValueError("The test scores do not match the competition papers.")
    if len(sample_ids) != len(competition_test_ids) or set(sample_ids) != competition_test_ids:
        raise ValueError("The sample submission does not match the competition papers.")
    if not branches or len(set(branches)) != len(branches):
        raise ValueError("The score cache must list its model columns without duplicates.")
    if len(families) != len(branches) or len(groups) != len(oof_ids):
        raise ValueError("Model families or paper groups are missing from the score cache.")
    if oof_gain.shape != (len(oof_ids), len(branches)) or test_gain.shape != (len(test_ids), len(branches)):
        raise ValueError("Score matrix dimensions do not match the paper IDs and model columns.")
    if oof_anchor.shape != (len(oof_ids),) or test_anchor.shape != (len(test_ids),):
        raise ValueError("Anchor scores do not match the paper IDs.")
    if not all(np.isfinite(scores).all() for scores in (oof_gain, test_gain, oof_anchor, test_anchor)):
        raise ValueError("The score cache has non-finite values.")

    with threadpool_limits(limits=1, user_api="blas"):
        priority = priorities(
            oof_gain, np.array([labels[pid] for pid in oof_ids]), test_gain,
            oof_anchor, test_anchor, groups, families,
            np.array([pid in front_matter for pid in test_ids]),
        )
    priority_by_id = dict(zip(test_ids, priority))
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("id", "priority"))
    writer.writerows((pid, f"{priority_by_id[pid]:.12g}") for pid in sample_ids)
    content = output.getvalue().encode("utf-8")
    if verify:
        digest = hashlib.sha256(content).hexdigest()
        if digest != SUBMISSION_SHA256:
            raise ValueError(f"Submission does not match the reference checksum: {digest}")
    return content


def write_submission(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as output:
            output.write(content)
    except FileExistsError:
        if path.read_bytes() != content:
            raise ValueError(f"{path} already exists with different content. Choose a new output path.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="Path to the original Kaggle ZIP.")
    parser.add_argument("--output", type=Path, default=ROOT / "submission.csv", help="Output CSV path.")
    args = parser.parse_args()
    try:
        content = build_submission(args.archive)
        write_submission(args.output, content)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Verified {args.output} against the reference submission.")
    print(f"SHA-256: {SUBMISSION_SHA256}")


if __name__ == "__main__":
    main()
