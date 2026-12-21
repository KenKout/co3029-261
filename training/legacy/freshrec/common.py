"""Small IO/metric helpers; no dependencies on historical pipelines or caches."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f: return list(csv.DictReader(f))


def write_rows(path, rows, fields=None):
    if fields is None:
        if not rows: raise ValueError("Empty tables require explicit schema")
        fields = list(rows[0])
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n"); writer.writeheader(); writer.writerows(rows)


def order(ids, priority):
    return np.array(sorted(np.flatnonzero(np.asarray(priority)>0), key=lambda i:(-float(priority[i]), str(ids[i]))), dtype=int)


def score(ids, priority, labels):
    labels = np.asarray(labels); selected = order(ids, priority)
    if not len(selected) or not (labels>1).any(): return 0.,0.,0.
    weights = 1/np.log2(np.arange(1,len(selected)+1)+1)
    q = float(weights@((labels[selected]-1)/4)/weights.sum())
    r = float((labels[selected]>1).sum()/(labels>1).sum())
    return (0. if q*r==0 else 2*q*r/(q+r)),q,r


def zscore(values):
    values = np.asarray(values,dtype=float)
    return (values-values.mean())/(values.std()+1e-9)


def priorities(values):
    values=np.asarray(values,dtype=float)
    if not len(values) or not np.isfinite(values).all(): raise ValueError("Invalid scores")
    return np.where(values>=np.quantile(values,.4), values-values.min()+1., 0.)


def checksums(directory):
    root=Path(directory)
    return {str(p.relative_to(root)):digest(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='checksums.json'}
