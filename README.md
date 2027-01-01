# Retrieval method comparison

This repository explores two questions. How much query time can approximate nearest-neighbor search save while recovering the same neighbors as exact search? How well can a model rank drug–target pairs when a protein has no training observations?

The experiments live in two independent Python projects. Each has its own `pyproject.toml` and `uv.lock`. Use Python 3.11 or 3.12 with [uv](https://docs.astral.sh/uv/). Start each setup block at the repository root in a Linux or WSL shell, then run the chosen notebook from top to bottom with its working directory set to the folder containing the notebook.

## Approximate nearest-neighbor search

```bash
cd annoy_hnsw
uv sync --locked --python 3.11
uv run jupyter notebook
```

If Annoy or hnswlib needs to compile from source, install a C++ compiler and build tools first (`build-essential` on Ubuntu).

| Notebook | Dataset | What varies |
| --- | --- | --- |
| [Annoy](annoy_hnsw/benchmark_annoy.ipynb) | GloVe-50 Angular | Number of trees and search budget (`search_k`) |
| [FAISS IVF-PQ](annoy_hnsw/benchmark_ivfpq.ipynb) | GloVe-50 Angular | Number of lists, lists probed, subquantizers and bits per code |
| [HNSW](annoy_hnsw/hnsw/hnsw_analysis.ipynb) | Fashion-MNIST | Graph connectivity and search budgets during construction and querying |
| [PyNNDescent](annoy_hnsw/pynndescent/experiments.ipynb) | Fashion-MNIST | Number of trees used to initialize the neighbor graph |

**Fashion-MNIST** is the easiest place to start. HNSW downloads the images through torchvision and PyNNDescent uses Keras. Both search flattened, normalized pixels. The HNSW notebook can run without `generate_embedding_set.py`, which produces separate ResNet embeddings.

**GloVe-50 Angular** requires [glove-50-angular.hdf5](https://ann-benchmarks.com/glove-50-angular.hdf5) from [ANN-Benchmarks](https://ann-benchmarks.com/). Save it directly in `annoy_hnsw/`. Both notebooks read the `train`, `test` and `neighbors` arrays from that file.

Recall@10 measures how many of the ten exact nearest neighbors appear in the ten returned results. For a speed comparison, choose a recall target and compare latency at that target on the same dataset and hardware. The GloVe and Fashion-MNIST runs use different vectors and query sets, so their timings do not support a single ranking across all four methods.

Annoy writes CSVs to `benchmark_results/`. IVF-PQ writes CSVs and `glove50_ivfpq.index` beside its notebook. HNSW saves `hnsw/results.json`, and PyNNDescent displays its results inline.

## Drug–target affinity prediction

The [Davis notebook](collab_filter_kernel_ridge_regression/davis.ipynb) and [KIBA Colab export](collab_filter_kernel_ridge_regression/kiba.py) evaluate two ways to hold out data.

- **Known drugs and targets** — Matrix factorization learns from observed affinities to predict missing pairs. Each drug and target in the evaluation set also appears in training.
- **Unseen targets** — Kernel ridge regression uses similarities between short protein sequence fragments to predict affinities for held-out proteins. Compare its error against the mean training affinity for each drug.

The first split tests whether the model can fill gaps in a known interaction matrix. The second tests generalization to new proteins. Compare each model with its baseline on the same split.

### Run Davis locally

The raw data comes from [DeepDTA](https://github.com/hkmztrk/DeepDTA). The following commands copy the three required files into the paths expected by the notebook. Skip the clone and copy steps if the data is already present.

```bash
cd collab_filter_kernel_ridge_regression
uv sync --locked --python 3.11
mkdir -p data/davis
git clone --depth 1 https://github.com/hkmztrk/DeepDTA.git data/DeepDTA
cp data/DeepDTA/data/davis/{ligands_can.txt,proteins.txt,Y} data/davis/
uv run jupyter notebook davis.ipynb
```

The cold-target experiment writes split summaries, validation scores, predictions and errors under `results/davis_cold/`. Rerunning training can overwrite the tracked Davis checkpoints in [saved_models](collab_filter_kernel_ridge_regression/saved_models/). That directory contains a matrix factorization checkpoint (`*_cf.npz`) and a cold-target checkpoint (`*_cold.npz`) for each dataset.

### Run KIBA in Colab

`kiba.py` contains IPython shell syntax and mounts Google Drive. Running `python kiba.py` will fail at the `!git clone` line.

1. Copy the export into a Colab notebook. Run the imports, Drive mount and DeepDTA clone in the first cell.
2. Run `%cd /content/DeepDTA/data/kiba` in a separate cell. The export comments out this command, and the data-loading code uses relative paths.
3. Run the remaining code in order, starting at the first `with open` statement.

The export writes `kiba_cf.npz` to `/content/drive/MyDrive/4020/saved_models/` and `kiba_cold.npz` to the current Colab directory. Copy the latter to persistent storage before the runtime ends if you want to keep it.
