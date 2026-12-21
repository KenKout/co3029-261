"""Load competition data. Test.csv is shipped as an RTF document wrapping CSV text."""
import csv
import html
import io
import re
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

_RTF_TOKEN = re.compile(r"\\'([0-9a-fA-F]{2})|\\u(-?\d+) ?|\\uc\d+ ?|\\([\\{}])")


def _decode_rtf_line(line: str) -> str:
    def repl(m):
        if m.group(1):
            return bytes([int(m.group(1), 16)]).decode("cp1252", errors="replace")
        if m.group(2):
            code = int(m.group(2))
            return chr(code + 65536 if code < 0 else code)
        if m.group(3):
            return m.group(3)
        return ""

    return _RTF_TOKEN.sub(repl, line)


def rtf_csv_to_text(raw: str) -> str:
    lines = raw.splitlines()
    start = next(i for i, l in enumerate(lines) if "id,title" in l)
    out = []
    for i, line in enumerate(lines[start:]):
        if i == 0:
            line = line[line.index("id,title"):]
        if line.endswith("\\"):
            line = line[:-1]
        elif line.endswith("}"):
            line = line[:-1]
        out.append(_decode_rtf_line(line))
    return "\n".join(out) + "\n"


def _read(path: Path) -> pd.DataFrame:
    raw = path.read_text(encoding="latin-1")
    if raw.startswith("{\\rtf"):
        text = rtf_csv_to_text(raw)
    else:
        text = path.read_text(encoding="utf-8")
    df = pd.read_csv(io.StringIO(text), quoting=csv.QUOTE_MINIMAL, keep_default_na=False)
    df["title"] = df["title"].map(html.unescape)
    df["authors"] = df["authors"].map(html.unescape)
    return df


def load_train() -> pd.DataFrame:
    return _read(DATA / "train.csv")


def load_test() -> pd.DataFrame:
    return _read(DATA / "Test.csv")


def load_sample() -> pd.DataFrame:
    return pd.read_csv(DATA / "Submission.csv")
