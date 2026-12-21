"""Build the 12 frozen embedding inputs used by Clean-C12."""

from pathlib import Path

import numpy as np
from src import data as original_data, embed as original_embed

from .cpu import check_embeddings
from .gpu import load_kernel, require_cuda


def build_embeddings(work: Path, output: Path) -> None:
    require_cuda()
    import torch
    from sentence_transformers import SentenceTransformer

    local, gpu = output / "local", output / "gpu"
    local.mkdir(parents=True, exist_ok=True)
    gpu.mkdir(parents=True, exist_ok=True)
    original_data.DATA = original_embed.DATA = work / "data"
    original_embed.EMB = local
    api_files = ("oai3l__title.npy", "oai3l__instr.npy", "oai3s__title.npy")
    if any(not (local / name).is_file() for name in api_files):
        try:
            original_embed._env()
        except KeyError as exc:
            raise ValueError(f"Set {exc.args[0]} for the embedding endpoint or supply the embedding cache.") from exc
    original_embed.main(["oai3l"], fields=("title", "instr"))
    original_embed.main(["oai3s", "bge"], fields=("title",))

    papers = original_embed.all_papers()
    titles = papers["title"].str.rstrip(".").tolist()
    prompt = "Instruct: Identify the research topic of this computer science paper title\nQuery: "
    for tag, model in (("qwen3e06", "Qwen/Qwen3-Embedding-0.6B"), ("qwen3e4", "Qwen/Qwen3-Embedding-4B")):
        path = local / f"{tag}__title.npy"
        if path.is_file():
            continue
        encoder = SentenceTransformer(
            model, device="cuda", trust_remote_code=True, model_kwargs={"torch_dtype": torch.float16},
        )
        vectors = encoder.encode([prompt + title for title in titles], batch_size=32, normalize_embeddings=True)
        np.save(path, vectors.astype(np.float32))
        del encoder
        torch.cuda.empty_cache()

    title_encoder = load_kernel("title_encoders", work, gpu)
    title_encoder.FROZEN_EMB_SPECS = [
        (tag, model, prefix, True, False)
        for tag, model, prefix, _, _ in title_encoder.FROZEN_EMB_SPECS
        if tag in {"specter2", "scincl", "e5l"} and not (gpu / f"{tag}__title.npy").is_file()
    ]
    if title_encoder.FROZEN_EMB_SPECS:
        title_encoder.extract_frozen_embeddings()
    if any(not (gpu / f"{tag}__title.npy").is_file() for tag in ("bgem3", "mxbai", "qwen3e8")):
        load_kernel("clean_encoders", work, gpu).extract_pure_title_sota_embs()
    check_embeddings(output)
