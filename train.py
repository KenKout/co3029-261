"""Train the final solution from its source inputs."""

import argparse
from pathlib import Path
import subprocess
import sys

from settings import ARCHIVE, ROOT

# Keep the original model code isolated from the public command-line interface.
sys.path.insert(0, str(ROOT / "training" / "legacy"))

from training.gpu import JOBS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "prepare", "embeddings", "cpu", "handoff", "gpu", "export"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="Original competition ZIP.")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "run", help="Folder for one training run.")
    parser.add_argument("--embedding-cache", type=Path, help="Use existing Clean-C12 embeddings instead of generating them.")
    parser.add_argument("--gpu-python", type=Path, help="Python executable for CUDA training in 'all'.")
    parser.add_argument("--handoff-python", type=Path, help="Optional separate Python for SetFit in 'all'.")
    parser.add_argument("--models-dir", type=Path, help="Local Kaggle model versions; omit to download via KaggleHub.")
    parser.add_argument("--job", choices=JOBS, help="Run only this GPU job.")
    parser.add_argument("--output", type=Path, help="New CSV path; defaults to WORK_DIR/submission.csv.")
    parser.add_argument("--require-exact", action="store_true", help="Fail if the CSV differs from the reference submission.")
    args = parser.parse_args()

    work = args.work_dir.resolve()
    embeddings = args.embedding_cache.resolve() if args.embedding_cache else work / "embeddings"

    def gpu_stage(stage: str, executable: Path | None = None) -> None:
        command = [str((executable or args.gpu_python or Path(sys.executable)).absolute()), str(Path(__file__).resolve())]
        command.extend([stage, "--work-dir", str(work)])
        if args.models_dir is not None:
            command.extend(["--models-dir", str(args.models_dir.resolve())])
        subprocess.run(command, check=True)

    try:
        if args.stage == "all":
            python = str((args.gpu_python or Path(sys.executable)).absolute())
            preflight = (
                "import sys\n"
                "from importlib.util import find_spec\n"
                "if find_spec('torch') is None:\n"
                "    sys.exit('Install CUDA-enabled PyTorch in the GPU environment.')\n"
                "import torch\n"
                "if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():\n"
                "    sys.exit('A CUDA GPU with native bfloat16 support is required for all stages.')\n"
            )
            result = subprocess.run([python, "-c", preflight], capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or "GPU availability check failed.")
        if args.stage in {"all", "prepare"}:
            from training.prepare import prepare

            prepare(args.archive, work)
        if args.stage == "all" and args.embedding_cache is None:
            gpu_stage("embeddings")
        if args.stage == "embeddings":
            from training.embeddings import build_embeddings

            build_embeddings(work, embeddings)
        if args.stage in {"all", "cpu"}:
            from training.cpu import train_cpu

            train_cpu(work, embeddings)
        if args.stage == "all":
            gpu_stage("handoff", args.handoff_python)
            gpu_stage("gpu")
        if args.stage == "handoff":
            from training.handoff import train_handoff

            train_handoff(work)
        if args.stage == "gpu":
            from training.gpu import train_gpu

            for name in ([args.job] if args.job else JOBS):
                train_gpu(work, name, args.models_dir)
        if args.stage in {"all", "export"}:
            from training.export import export

            export(args.archive, work, args.output or work / "submission.csv", require_exact=args.require_exact)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
