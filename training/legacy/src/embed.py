"""Compute and cache sentence embeddings of paper text with pretrained models.

Usage: uv run python -m src.embed [model ...]
Cache: data/emb/<model>__<field>.npy, rows aligned with ids in data/emb/ids.npy
"""
import json
import sys

import numpy as np
import pandas as pd

from .data import DATA, load_test, load_train

EMB = DATA / "emb"
MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "specter": "sentence-transformers/allenai-specter",
    "bge": "BAAI/bge-base-en-v1.5",
}
# OpenAI-compatible embedding endpoints; key/base read from env (.env, never committed)
API_MODELS = {
    "oai3l": "text-embedding-3-large",
    "oai3s": "text-embedding-3-small",
}


def _env():
    import os
    env = DATA.parent / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    return os.environ["HCMUT_API_BASE"].rstrip("/"), os.environ["HCMUT_API_KEY"]


def api_encode(model, items, batch=64):
    import time
    import urllib.request

    base, key = _env()
    out = []
    for s in range(0, len(items), batch):
        body = json.dumps({"model": model, "input": [t[:6000] for t in items[s:s + batch]]}).encode()
        for t in range(8):
            try:
                req = urllib.request.Request(f"{base}/embeddings", data=body, headers={
                    "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = sorted(json.load(r)["data"], key=lambda d: d["index"])
                break
            except Exception as e:
                print("retry", s, e, flush=True)
                time.sleep(2 * 2 ** t)
        else:
            raise RuntimeError("embedding request failed")
        out += [d["embedding"] for d in data]
    X = np.asarray(out, dtype=np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def all_papers():
    df = pd.concat([load_train(), load_test()], ignore_index=True)
    s2 = DATA / "external" / "s2.jsonl"
    if s2.exists():
        ext = pd.DataFrame([json.loads(l) for l in s2.open()]).drop_duplicates("id", keep="last")
        ext["tldr_text"] = ext["tldr"].map(lambda t: t.get("text") if isinstance(t, dict) else None)
        df = df.merge(ext[["id", "abstract", "tldr_text", "citationCount", "influentialCitationCount",
                           "referenceCount", "match"]], on="id", how="left")
    return df.sort_values("id").reset_index(drop=True)


def texts(df, field):
    title = df["title"].str.rstrip(".")
    if field == "title":
        return title.tolist()
    if field == "vtitle":
        return (df["venue"].str.upper() + " " + df["year"].astype(str) + ": " + title).tolist()
    if field == "instr":
        return ("Research paper title in logic / AI / verification: " + title).tolist()
    extra = df["abstract"].fillna(df["tldr_text"]).fillna("")
    if field == "tldr":
        extra = df["tldr_text"].fillna(df["abstract"]).fillna("")
    sep = " [SEP] " if field != "tldr" else ". "
    return [t + (sep + e if e else "") for t, e in zip(title, extra)]


def load(model, field):
    ids = np.load(EMB / "ids.npy")
    return ids, np.load(EMB / f"{model}__{field}.npy")


def main(models, fields=("title", "abs")):
    EMB.mkdir(parents=True, exist_ok=True)
    df = all_papers()
    np.save(EMB / "ids.npy", df["id"].values)
    for name in models:
        if name in API_MODELS:
            for field in fields:
                path = EMB / f"{name}__{field}.npy"
                if not path.exists():
                    X = api_encode(API_MODELS[name], texts(df, field))
                    np.save(path, X)
                    print("saved", path, X.shape, flush=True)
            continue
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer(MODELS[name], device="cpu")
        m.max_seq_length = 256
        for field in fields:
            path = EMB / f"{name}__{field}.npy"
            if path.exists():
                continue
            X = m.encode(texts(df, field), batch_size=32, normalize_embeddings=True, show_progress_bar=False)
            np.save(path, X.astype(np.float32))
            print("saved", path, X.shape, flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    fields = ("title", "abs")
    if "--title-only" in args:
        args.remove("--title-only")
        fields = ("title",)
    if "--fields" in args:
        i = args.index("--fields")
        fields = tuple(args[i + 1].split(","))
        del args[i:i + 2]
    main(args or list(MODELS), fields)
