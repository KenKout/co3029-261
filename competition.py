"""Read the original Kaggle data used to build the submission."""

import csv
import hashlib
import html
import io
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

from rtf_reader import rtf_to_text
from settings import ARCHIVE_SHA256

FRONT_MATTER = re.compile(
    r"^(?:proceedings|joint proceedings|preface|foreword|editorial|introduction|table of contents|"
    r"author index|program committee|list of reviewers|front matter|back matter|title page|"
    r"welcome message|message from|in memoriam|erratum|corrigendum)\b|"
    r"\b(?:proceedings of the|conference proceedings|workshop proceedings)\b|"
    r"\b\d+(?:st|nd|rd|th)\s+(?:international\s+)?(?:conference|symposium|workshop)\b.*\b\d{4}\b",
    re.IGNORECASE,
)


def read_rows(raw: bytes) -> list[dict[str, str]]:
    text = raw.decode("utf-8-sig")
    if text.lstrip().startswith("{\\rtf"):
        text = rtf_to_text(text)
        text = re.sub(r"\\'([a-fA-F0-9]{2})", lambda m: bytes.fromhex(m[1]).decode("cp1252"), text)
    return list(csv.DictReader(io.StringIO(text), strict=True))


def open_competition_archive(archive: Path) -> ZipFile:
    raw = archive.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"Expected the original ZIP from Kaggle: {archive}")
    return ZipFile(io.BytesIO(raw))


def read_competition(archive: Path) -> tuple[dict[str, int], set[str], set[str], list[str]]:
    """Return the non-ICLP labels, test IDs, front matter IDs, and sample order."""
    with open_competition_archive(archive) as source:
        train = read_rows(source.read("train.csv"))
        test = read_rows(source.read("Test.csv"))
        sample_ids = [row["id"] for row in read_rows(source.read("Submission.csv"))]

    labels = {row["id"]: int(row["Label"]) for row in train if row["venue"] != "iclp"}
    test_ids = {row["id"] for row in test}
    front_matter = set()
    for row in test:
        title = " ".join(unicodedata.normalize("NFC", html.unescape(row["title"])).split())
        if FRONT_MATTER.search(title):
            front_matter.add(row["id"])
    return labels, test_ids, front_matter, sample_ids
