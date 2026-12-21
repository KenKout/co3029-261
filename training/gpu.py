"""Train the GPU models used in the final solution."""

from dataclasses import dataclass
from importlib import import_module
import importlib.util
from pathlib import Path

KERNELS = Path(__file__).resolve().parent / "legacy" / "kernels"

# Kaggle model version used in the original run, plus an inner folder when needed.
MODEL_SOURCES = {
    "bge": ("yethukmutt/bge-m3/transformers/m3/1", "bge-m3"),
    "reranker": ("andreasbis/baai-bge-reranker-v2-m3/transformers/default/1", ""),
    "modernbert": ("answer-ai/modernbert/transformers/large/2", ""),
    "storm": ("serhiikharchuk/llama-3.1-storm-8b/transformers/llama-3.1-storm-8b-bf16/1", ""),
}


@dataclass(frozen=True)
class Job:
    prefix: str
    tags: tuple[str, ...]
    models: tuple[str, ...] = ()

    def family(self, tag: str) -> str:
        is_encoder = self.prefix in {"E_", "E2_"} or "_m3_" in tag or tag.endswith("_m3")
        family = "encoder" if is_encoder else "language_model"
        return f"abstract_{family}" if self.prefix.startswith("CABS_") else family


JOBS = {
    "llm": Job("C_", ("qwen25_7b_logit",)),
    "llm_clean": Job("C2_", ("llama31_8b_clean_logit",)),
    "title_encoders": Job("E_", ("bgeb_title_m3", "specter2_title_m3")),
    "clean_encoders": Job("E2_", ("m3_clean_bgel", "m3_clean_e5l", "m3_clean_scincl", "m3_clean_specter2")),
    "science_abstracts": Job("CABS_S_", ("bgel_abs_m3", "e5l_abs_m3")),
    "bge_m3": Job("CR3_", ("bge_m3_clean_m3_bf16",), ("bge",)),
    "rtx_v2_elite": Job("CV2E_", (
        "bge_reranker_v2_m3_m3_bf16", "modernbert_large_m3_bf16", "llama31_storm_8b_v2_bf16",
    ), ("reranker", "modernbert", "storm")),
    "rtx_v2_fast": Job("CV2F_", ("bge_m3_auth_m3_v2_bf16",), ("bge",)),
    "rtx_c1_abs_enc": Job("CABS_E_", ("bge_m3_abs_m3_bf16", "bge_reranker_v2_m3_abs_m3_bf16"), ("bge", "reranker")),
    "rtx_c2_abs_llm": Job("CABS_L_", ("llama31_storm_8b_abs_bf16",), ("storm",)),
    "rtx_c7_abs_pure": Job("CABS_P_", (
        "bge_m3_abs_pure_m3_bf16", "bge_reranker_v2_m3_abs_pure_m3_bf16", "llama31_storm_8b_abs_pure_bf16",
    ), ("bge", "reranker", "storm")),
}


def require_cuda():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install CUDA PyTorch and requirements-gpu.txt in the GPU environment.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("This stage needs a CUDA GPU. Run it on a GPU host.")
    return torch


def load_kernel(name: str, work: Path, output: Path):
    # Both training groups use the same abstract runner with different model lists.
    source = "rtx_c1_abs_enc" if name == "rtx_c2_abs_llm" else name
    spec = importlib.util.spec_from_file_location(name, KERNELS / f"{source}.py")
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    kernel.OUT = output
    kernel.find_data_dir = lambda: work / "data"
    return kernel


def model_dirs(models: tuple[str, ...], local: Path | None) -> list[Path]:
    sources = []
    for key in models:
        handle, subdir = MODEL_SOURCES[key]
        if local is None:
            import kagglehub

            path = Path(kagglehub.model_download(handle)) / subdir
        else:
            path = local / handle / subdir
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"Missing model config: {path / 'config.json'}")
        sources.append(path)
    return sources


def expected_files(output: Path, tags: tuple[str, ...]) -> list[Path]:
    return [output / f"{split}_{tag}.csv" for tag in tags for split in ("oof", "test")]


def train_gpu(work: Path, name: str, models: Path | None = None) -> None:
    torch = require_cuda()
    job = JOBS[name]
    if job.models and not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"{name} needs a GPU with native bfloat16 support.")
    output = work / "gpu" / name
    output.mkdir(parents=True, exist_ok=True)
    needed = tuple(tag for tag in job.tags if not all(path.is_file() for path in expected_files(output, (tag,))))
    if not needed:
        print(f"{name}: scores already exist in this run.")
        return
    kernel = load_kernel(name, work, output)
    if name == "bge_m3":
        (source,) = model_dirs(job.models, models)
        kernel.find_model_dirs = lambda: [source]
        kernel.resolve_model_dir_optional = lambda _, hints: source if hints[0] == "bge-m3" else None
        kernel.main()
    elif job.models:
        selected = [config for config in kernel.CATALOG if config["tag"] in needed]
        dirs = dict(zip(job.models, model_dirs(job.models, models), strict=True))
        by_tag = {
            config["tag"]: dirs[next(
                key for key, prefix in (
                    ("reranker", "bge_reranker"), ("bge", "bge_m3"),
                    ("modernbert", "modernbert"), ("storm", "llama31_storm"),
                ) if config["tag"].startswith(prefix)
            )]
            for config in selected
        }
        kernel.CATALOG = selected
        kernel.find_model_dirs = lambda: list(dirs.values())
        # Use the recorded model version rather than matching part of its name.
        by_hint = {tuple(config["hints"]): by_tag[config["tag"]] for config in selected}
        kernel.resolve_dir = lambda _, hints: by_hint[tuple(hints)]
        kernel.main()
    else:
        if name == "title_encoders":
            configs = kernel.GPU0_ENC_JOBS + kernel.GPU1_ENC_JOBS
            worker = kernel.run_enc_worker
        else:
            configs = kernel.GPU0_JOBS + kernel.GPU1_JOBS
            worker = kernel.run_worker
        selected = [config.copy() for config in configs if config["tag"] in needed]
        if name in {"llm", "llm_clean"}:
            import_module("bitsandbytes")
            for config in selected:
                config["fallback_model"] = config["model"]
        worker(selected, name)

    missing = [path.name for path in expected_files(output, job.tags) if not path.is_file()]
    if missing:
        raise RuntimeError(f"{name} did not create these predictions: {', '.join(missing)}. See {output} for its log.")
