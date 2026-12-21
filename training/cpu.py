"""Train the seven Clean-C12 branches with the historical features."""

from pathlib import Path

from boost import classical, clean_cpu, clean_cpu_v2
from threadpoolctl import threadpool_limits

from .prepare import load_rows

MODEL_NAMES = tuple(name for name, _, _ in clean_cpu_v2.BALANCED_C12_SPECS)


def check_embeddings(embeddings: Path) -> None:
    required = [embeddings / "local" / "ids.npy"]
    for name in MODEL_NAMES:
        filename = f"{name}.npy"
        if not (embeddings / "local" / filename).is_file():
            required.extend([embeddings / "gpu" / "emb_ids.npy", embeddings / "gpu" / filename])
    missing = sorted({str(path) for path in required if not path.is_file()})
    if missing:
        raise ValueError("Missing Clean-C12 inputs:\n  " + "\n  ".join(missing))


def train_cpu(work: Path, embeddings: Path) -> None:
    check_embeddings(embeddings)
    classical.EMB_DIR = embeddings / "local"
    classical.TAGS_CSV = work / "data" / "llm" / "tags.csv"
    classical.S2_JSONL = work / "data" / "external" / "s2.jsonl"
    classical.GLOSS_CSV = work / "data" / "unused_gloss.csv"  # These heads use titles.
    clean_cpu.ROOT = work
    # Reuse the original ID-aligned embedding reader with an explicit GPU cache folder.
    classical.GPU_EMB_DIR = embeddings / "gpu"
    with threadpool_limits(limits=1):
        clean_cpu_v2.run_clean_cpu_v2(
            run_rep5x5=False, training_data=load_rows(work), output=work / "clean_cpu.json",
        )
