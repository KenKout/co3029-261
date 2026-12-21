# CO3029 — Paper Reading Priority

This project ranks computer science papers for the
[Assignment Data Mining - 261](https://www.kaggle.com/competitions/assignment-data-mining-261)
competition. The Minimax stack combines a nested ridge anchor with scores from
text, metadata, and language models to select and rank the papers most worth reading.

## 1. Recreate the reference submission

Download the ZIP from the [competition data page](https://www.kaggle.com/competitions/assignment-data-mining-261/data)
and save it as `data/assignment-data-mining-261.zip`. Keep it zipped.
Run these commands from the repo root on Linux:

```bash
uv venv --python 3.14.4
uv pip sync --python .venv/bin/python requirements.txt
.venv/bin/python reproduce.py
```

This writes `submission.csv` with a priority for every test paper. It fits the
final stack on the saved scores in `data/phase_c_scores.npz` and checks that the
output matches the reference submission byte for byte. It runs entirely on CPU.

## 2. Train the models again

Training starts with the competition ZIP and `data/training_inputs.zip`. The second ZIP
contains the fixed train/validation split and extra inputs used by this recipe: glosses
(short topic descriptions), title tags, and abstract, author, and citation metadata.
These inputs include saved data from OpenAlex and Semantic Scholar. This ZIP contains
no branch predictions, competition labels, or embeddings.

Training regenerates the embedding inputs, fits the individual models, and fits the
final stack with the new scores. Use a Linux machine with NVIDIA CUDA. The largest jobs
were designed for an RTX Pro 6000 with 96 GB of GPU memory. The training code downloads
pretrained models from Hugging Face and Kaggle unless the weights are already available.
Access to any gated weights must be set up in those clients.

The three API embedding files use an OpenAI-compatible endpoint. Set `HCMUT_API_BASE`
to its base URL (ending in `/v1`) and `HCMUT_API_KEY` in the GPU process environment.
The endpoint must offer `text-embedding-3-large` and `text-embedding-3-small`.
If you already have the 12 embedding files and their ID indexes, use `--embedding-cache`
to skip generating them. They are not needed for the CPU replay above.

### Install the training libraries

Keep the CPU, GPU, and SetFit environments separate. SetFit is the method used to
fine-tune four sentence encoders. Its training recipe uses older NumPy and scikit-learn.

```bash
uv venv --python 3.14.4
uv pip sync --python .venv/bin/python requirements-train.txt
uv venv --python 3.12 .venv-gpu
uv venv --python 3.12 .venv-setfit
```

Install CUDA-enabled PyTorch in both GPU environments using the
[PyTorch install guide](https://pytorch.org/get-started/locally/).
The SetFit run used PyTorch 2.11.0 with CUDA 13.0. Then install:

```bash
uv pip install --python .venv-gpu/bin/python -r requirements-gpu.txt
uv pip install --python .venv-setfit/bin/python -r requirements-setfit.txt
```

### Run the full pipeline

```bash
.venv/bin/python train.py all \
  --gpu-python .venv-gpu/bin/python \
  --handoff-python .venv-setfit/bin/python
```

The new CSV is `run/submission.csv`. The script prints its SHA-256 and reports
whether it matches the reference submission. Use `--require-exact` to write the
CSV only if it matches.
Use a new `--work-dir` for a clean run. To run one stage at a time, use:

```bash
.venv/bin/python train.py prepare
.venv-gpu/bin/python train.py embeddings
.venv/bin/python train.py cpu
.venv-setfit/bin/python train.py handoff
.venv-gpu/bin/python train.py gpu
.venv/bin/python train.py export
```

- `handoff` trains the ridge anchor. It uses a TF-IDF model, three frozen
  encoders, and four SetFit profiles. The SetFit models are refit within each
  inner split so the anchor can learn from held-out scores.
- `gpu` trains the other 21 encoder and language-model branches. Use `gpu --help`
  to see job names, or `gpu --job NAME` to run only one group of models.
- `--models-dir` accepts a folder containing the exact Kaggle model versions under
  their `<owner>/<model>/transformers/<variation>/<version>/` paths. See
  [`training/gpu.py`](training/gpu.py) for the version list.
- An existing embedding folder must have `local/ids.npy` and `gpu/emb_ids.npy`
  next to their respective `.npy` files. Do not mix vectors with ID indexes from
  a different run.

CPU replay has been verified byte for byte. A fresh GPU run can give different
scores because of model versions, libraries, and GPU arithmetic. A full GPU
retrain has not yet been verified.

## How the final stack works

The data is split into four development folds and one confirmation fold.
For each paper used to fit the stack, its scores come from models that did
not train on that paper. The nested ridge anchor gets 40% of the final weight.
A nonnegative ridge fit combines the remaining models with a penalty of 150,
and caps the Clean-C12 family at 20% of the total weight. The resulting score
selects and orders the top 60% of papers after front matter has been demoted.

On the confirmation fold, the saved run scored **H = 0.63167**, with
**Q = 0.52644** (relevance) and **R = 0.78947** (recall).

[`solution.toml`](solution.toml) records the final stack settings and reference
checksums. [`stack.py`](stack.py) implements the ranking, [`reproduce.py`](reproduce.py)
recreates the reference submission, and [`train.py`](train.py) coordinates training.
