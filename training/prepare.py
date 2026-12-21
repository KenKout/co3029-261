"""Build training rows from the competition ZIP and frozen extra inputs."""

import csv
import io
from pathlib import Path
from zipfile import ZipFile

from freshrec.data import decode, groups
import pandas as pd

from competition import open_competition_archive
from settings import ROOT

SUPPLEMENT = ROOT / "data" / "training_inputs.zip"
STAGES = ("dev0", "dev1", "dev2", "dev3", "confirmation", "full")


def prepare(archive: Path, work: Path) -> None:
    with open_competition_archive(archive) as source:
        train_raw = source.read("train.csv")
        test_raw = source.read("Test.csv")
    train, _ = decode(train_raw, labeled=True)
    test, _ = decode(test_raw, labeled=False)

    data = work / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "train.csv").write_bytes(train_raw)
    (data / "Test.csv").write_bytes(test_raw)

    with ZipFile(SUPPLEMENT) as source:
        extra_rows = csv.DictReader(io.StringIO(source.read("supplement.csv").decode()))
        extra_by_id = {row["id"]: row for row in extra_rows}
        for filename in ("external/s2.jsonl", "external/abstracts_openalex_v1/abstracts.jsonl", "llm/tags.csv"):
            target = data / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read(filename))

    all_rows = train + test
    for row, group in zip(all_rows, groups(all_rows), strict=True):
        row.update(extra_by_id[row["id"]], group=group, year_int=int(row["year"] or 2020))
    train_frame = pd.DataFrame(train)
    if set(train_frame["handoff_stage"]) != set(STAGES[:-1]):
        raise ValueError("Unexpected training stages")
    if train_frame.groupby("group")["handoff_stage"].nunique().gt(1).any():
        raise ValueError("Duplicate paper group crosses training stages")
    train_frame.to_csv(data / "train_boost.csv", index=False)
    pd.DataFrame(test).to_csv(data / "test_boost.csv", index=False)
    print(f"Prepared {len(train)} training papers and {len(test)} test papers.")


def load_rows(work: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = work / "data"
    return tuple(
        pd.read_csv(data / name, keep_default_na=False, dtype={"id": str, "year": str})
        for name in ("train_boost.csv", "test_boost.csv")
    )
