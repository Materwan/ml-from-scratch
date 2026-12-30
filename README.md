# ml-from-scratch

A dense neural network written by hand in NumPy: forward pass, backpropagation and gradient descent, no framework. The point is not performance but watching every gradient go by.

**Status**: v0.1 (tagged; checklist below complete). What exists: a fully connected MLP built from a YAML config, ReLU in the hidden layers, sigmoid or softmax at the output, binary and sparse categorical cross-entropy, gradient descent (full batch or mini-batch, reshuffled each epoch), an optional validation split with its accuracy per epoch, a per-run log, a PyTorch reference for comparison, and a test suite (142 tests) that checks the gradients numerically. The demos learn XOR and three generated clusters; the MNIST config reaches 97.78 % validation accuracy.

## Why this repo

Write the algorithm before calling the library. A neural network fits in about a hundred lines of NumPy; once you have written the backward pass by hand and checked it numerically, PyTorch's `nn.Linear` has no secrets left.

Phase goal: a clean, tested v0.1 before 20 December 2026.

## What works

- Architecture from the YAML config: input size, then a list of `(size, activation)` layers;
- He initialisation for the weights (normal, standard deviation `sqrt(2 / n_in)`), biases start at zero;
- a single top-level `seed` in the config seeds NumPy before the weights are drawn, so the same config gives the same run;
- forward pass for any number of layers, including a single layer (logistic regression);
- ReLU for hidden layers, sigmoid (`binary_crossentropy`) or softmax (`sparse_categorical_crossentropy`) for the output layer;
- mean binary cross-entropy, with `eps = 1e-7` clipping to avoid `log(0)`, and sparse categorical cross-entropy for integer class labels;
- full backpropagation: output `dZ = (ŷ - y) / m`, then layer by layer upwards;
- gradient descent update of weights and biases, full batch or mini-batch (samples reshuffled at each epoch, see below);
- optional validation split: the last `val_split` fraction of the samples is evaluated after each epoch, without updating the weights;
- datasets: `xor` (built in) and `npz` (a file with arrays `X` and `y`);
- config validation: missing keys, unexpected keys and wrong types are reported with their path;
- per-run directory `runs/<timestamp>/`: a copy of the config, the environment and git commit (`env.txt`), `history.csv` (one row per epoch) and checkpoints (`best.npz`, `last.npz`);
- `load_checkpoint` rebuilds a model from a run directory, with the weights of a saved checkpoint;
- checkpoint writes retry for about two seconds when the file is locked (Windows), then fail;
- XOR learned with the example config (2 inputs, 16 ReLU hidden units, 1 sigmoid output);
- a 3-class softmax model learns three clusters in the tests, and `backward` matches finite differences of the loss.

Only ReLU has a hidden-layer derivative.

## Requirements and install

Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Dependencies: NumPy, PyYAML (config loading) and tqdm (progress bar). `torch` and `torchvision` are an optional extra (`uv sync --extra bench`), used by the PyTorch reference in `benchmarks/` and by `benchmarks/data.py` (MNIST download). pytest is a dev dependency.

## Configuration

Model, data and training loop live in a YAML file. The repository ships `example.yaml`:

```yaml
epochs: 500
seed: 42
model:
  input_size: 2
  loss: binary_crossentropy
  learning_rate: 1
  layers:
    - size: 16
      activation: relu
    - size: 1
      activation: sigmoid
data:
  name: xor
  batch_size: 4
  val_split: 0.0
```

| Key | Required | Meaning |
|---|---|---|
| `epochs` | yes | number of passes over the training set |
| `seed` | yes | seed for NumPy, set before the weights are drawn |
| `model.input_size`, `model.loss`, `model.learning_rate`, `model.layers` | yes | the network (see below) |
| `data.name` | yes | `xor`, `clusters` (three generated classes) or `npz` |
| `data.path` | for `npz` | path to the `.npz` file |
| `data.batch_size` | yes | positive; samples per gradient update |
| `data.val_split` | yes | fraction in `[0, 1)` of the last samples held out as a validation set |

Unknown keys are rejected, so `seed` must sit at the top level, not under `model`. Check a config without training it:

```python
from ml_from_scratch.config import check_config
check_config("example.yaml")
```

Accepted activations: `relu`, `sigmoid`, `softmax`. Only `relu` has a hidden-layer derivative, so it is the only activation that trains in a hidden layer; `softmax` is meant for a multi-class output layer. Accepted losses: `binary_crossentropy` (with `sigmoid`) and `sparse_categorical_crossentropy` (with `softmax`, integer class labels, shape (1, m)). The former names `logloss`, `categorical_logloss` and `categorical_crossentropy` are rejected.

## Run

Run from the repository root, because the default config path is relative:

```bash
uv run python -m ml_from_scratch.main
uv run python -m ml_from_scratch.main my_config.yaml
```

Without argument, `main` loads `./example.yaml`. It trains for `epochs` epochs, shows the loss in a progress bar and prints the run directory. Each run creates `runs/<timestamp>/` with:

- `config.yaml`: a copy of the config used;
- `env.txt`: Python, OS and numpy versions on the first line, and the git commit (marked `dirty` if there are uncommitted or untracked changes, `unknown` outside a git repository) on the second;
- `history.csv`: one row per epoch, with the columns `epoch`, `train_loss`, `lr`, `train_s`, `total_s`, `finished_at`, plus `test_loss`, `test_s` and `test_acc` when `val_split` is not 0 (`test_acc` is the accuracy on the validation samples, read after each epoch);
- `best.npz` and `last.npz`: the checkpoints described below.

If `epochs` is 0, no checkpoint is written.

The same config can be compared with the PyTorch reference in `benchmarks/`. Both models start from the same weights and see the same batches, and the script prints their loss per epoch and the largest difference (no run directory is written):

```bash
uv run python -m benchmarks.run --config example.yaml
```

On MNIST (`mnist.yaml`: 784 → 128 ReLU → 10 softmax, batch 64, learning rate 0.1, 15 epochs, 50 000 training and 10 000 validation samples), the two models give nearly the same loss per epoch: the largest difference over the 15 epochs is `max |diff| = 3.31e-04`, at epoch 6. The gap is larger than on the small tests (`1e-5`) and does not grow steadily; the likely cause is the PyTorch side running in float32 against float64 NumPy, not checked separately:

```bash
uv run python -m benchmarks.run --config mnist.yaml
```

### MNIST target (written before the run)

`mnist.yaml` is trained once with the NumPy model. Settings: 784 → 128 (ReLU) → 10 (softmax), `sparse_categorical_crossentropy`, SGD without momentum, learning rate 0.1, batch 64, 15 epochs, seed 42, 50 000 training samples and 10 000 validation samples (the last 10 000 of the 60 000 training images).

**Target: 97 % accuracy on the 10 000 validation samples** after the last epoch. The official 10 000-image test split is not used for this number.

Command: `uv run python -m ml_from_scratch.main mnist.yaml` (after `uv run python -m benchmarks.data`, which writes `data/mnist.npz`).

**Timing.** The target was committed in `2851a2f`, after the comparison run in `7826ab6` (same config and seed, which does not measure accuracy). The result below comes from a rerun on the commit that contains the accuracy code.

**Result**, reproduced locally on commit `f7dd553` (files in `results/mnist_v0.1/`: `history.csv`, `env.txt`): validation accuracy after the last epoch (15) **97.78 %**, target met; train accuracy 99.99 %. The checkpoint with the lowest validation loss is epoch 10 (loss 0.0801, accuracy 97.75 %). The gap between train and validation accuracy shows some overfitting; no regularisation was tried.

MNIST can be downloaded once with the `bench` extra. It writes `data/mnist.npz`: the training split (60,000 images) as `X`, `y`, and the official test split (10,000 images) as `X_test`, `y_test`, both flattened to `(784, m)` and normalised with mean 0.1307 and std 0.3081:

```bash
uv run python -m benchmarks.data
```

## Checkpoints

Two files hold the weights, as NumPy archives with the arrays `W0`, `b0`, `W1`, `b1`, ... and the metadata `epoch`, `train_loss` (and `test_loss` when there is a validation set):

- `best.npz`: the epoch with the lowest validation loss, or the lowest training loss when `val_split` is 0;
- `last.npz`: the weights after the final epoch.

Epochs are numbered from 1, as in `history.csv`. To rebuild a model from a run:

```python
from pathlib import Path
from ml_from_scratch.model import load_checkpoint

model, epoch, loss = load_checkpoint(Path("runs/<timestamp>"))              # best.npz
model, epoch, loss = load_checkpoint(Path("runs/<timestamp>"), "last.npz")  # final weights
```

`load_checkpoint` reads `config.yaml` from the run directory to rebuild the architecture, then replaces the weights.

If training raises an exception, the run directory is removed.

## Tests

```bash
uv run pytest
```

The suite (142 tests) covers:

- `test_activations.py`: ReLU, its derivative, sigmoid and softmax, including the overflow case;
- `test_model.py`: weight and bias shapes, building a model from a config, single-layer and softmax forward passes, evaluation leaving the weights unchanged, input and config validation, the loss/activation pairing rules (and the rejection of the old loss names), and the retry of a checkpoint write on a locked file;
- `test_forward_update.py`: forward pass against a NumPy reference, and the SGD update;
- `test_gradients.py`: `backward` against central finite differences for every parameter, for 1 to 4 layers, plus shape checks, error paths (including softmax in a hidden layer), and a 3-output softmax model checked numerically;
- `test_loss.py`: binary cross-entropy values, batch mean, saturation and shape errors; categorical cross-entropy value, saturation and shape error;
- `test_config.py`: `check_config` (types, optional `path`, unexpected keys, a missing top-level `seed`, a `seed` under `model`), `load_config` (returns the config, train and test datasets, epochs and seed), `copy_config`;
- `test_dataset.py`: the validation split, mini-batching, `load_data` for `xor` and `npz`, and its input checks;
- `test_shuffle.py`: the three-class generator (balanced, mixed so every split has all classes), the per-epoch shuffle (same samples and labels, same batch sizes, reproducible from seed and epoch, different each epoch), and accuracy for a sigmoid and a softmax output;
- `test_log.py`: timestamps, run directory names (two runs in the same second get two directories), `env.txt` (including the extra dependency versions on its first line), and CSV column order;
- `test_train.py`: XOR is learned with the example config, training lowers the loss (full batch and mini-batch), the history CSV columns, the test loss column, the logged epoch loss is the mean over the samples, the checkpoints (`last.npz` holds the final weights, `best.npz` the best epoch, and a stored test loss of 0.0 is read as 0.0), and a 3-class softmax model learns three clusters;
- `test_data.py` (no network): the MNIST conversion (`to_arrays` shapes, dtypes and normalisation, and the `to_npz` file with the train and test splits);
- `test_main.py`: `run_scratch` gives the same weights for the same seed and different ones for a different seed, and records the numpy version; `main` writes the run directory with its checkpoints, rejects two arguments, and removes the run directory when training fails.
- `test_torch_ref.py` (skipped without `torch`): one epoch of the PyTorch reference matches the NumPy model on XOR and on a 3-class softmax (same weights, losses and `W`/`b` within `1e-5`), and a `last.pt` checkpoint reloads with the same weights.

`conftest.py` runs every test in a temporary directory, so the `runs/` logs stay out of the repo.


## How it works

**Forward pass.** For each layer:

$$z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = \mathrm{ReLU}(z^{(l)})$$

and at the output $\hat{y} = \sigma(z^{(L)})$ (or softmax). Intermediate activations are cached: the backward pass needs them.

**Loss.** Binary cross-entropy, averaged over the batch:

$$\mathcal{L} = -\frac{1}{m} \sum_{i=1}^{m} \left[ y_i \log \hat{y}_i + (1 - y_i) \log (1 - \hat{y}_i) \right]$$

**Backpropagation.** Sigmoid and cross-entropy collapse nicely: at the output, $dZ^{(L)} = (\hat{y} - y)/m$, the `1/m` coming from the batch average. Then, going back up:

$$dZ^{(l)} = \left( W^{(l+1)\top} dZ^{(l+1)} \right) \odot \mathrm{ReLU}'(z^{(l)})$$
$$dW^{(l)} = dZ^{(l)} a^{(l-1)\top}, \qquad db^{(l)} = \sum_i dZ^{(l)}_i$$

where $a^{(0)} = X$.

**Update.**

$$\theta \leftarrow \theta - \eta \, d\theta$$

## Layout

| File | Role |
|---|---|
| `ml_from_scratch/model.py` | `Model`: validation, initialisation, `from_conf`, `forward`, `calc_loss`, `backward`, `update`, `train` (epoch loop with validation, checkpoints and a tqdm progress bar), `load_checkpoint`; activation and loss tables; `run_scratch`, which seeds NumPy, builds the model, creates the run and trains |
| `ml_from_scratch/config.py` | `check_config`, `load_config` (config, train and test datasets, epochs, seed), `copy_config`: YAML reading and structure validation |
| `ml_from_scratch/dataset.py` | `load_data`, the `xor`, `clusters` and `npz` sources, validation split, mini-batching and `shuffle_batches` |
| `ml_from_scratch/log.py` | run directory creation, `env.txt` (environment, extra dependency versions and git commit), CSV helpers |
| `ml_from_scratch/main.py` | entry point: calls `run_scratch` on the config file |
| `benchmarks/` | `run.py` (NumPy and PyTorch side by side, per-epoch loss table), `torch_ref.py`, a PyTorch version of the same model and loop for comparison, and `data.py`, the MNIST download to `data/mnist.npz` |
| `example.yaml` | example config: model and XOR data |
| `clusters.yaml` | three-class softmax config on generated clusters (`clusters`) |
| `mnist.yaml` | MNIST config: 784-128-10, reads `data/mnist.npz` |
| `tests/` | pytest suite (see above), with `conftest.py` |
| `pyproject.toml` | project metadata, dependencies (`torch` and `torchvision` in the `bench` extra), pytest settings |

## Known limitations

- The output layer must be sigmoid + `binary_crossentropy`, or softmax + `sparse_categorical_crossentropy`: `backward` uses `ŷ - y` there, so `Model.__init__` raises `ValueError` on any other pairing of the last layer's activation and the loss.
- Hidden layers need a derivative in `ACTIVATION_DERIVATIVES`, so only ReLU works there today; `sigmoid` or `softmax` in a hidden layer raises an error in `backward`.
- Mini-batches are reshuffled each epoch from `seed` and the epoch number (`shuffle_batches`), so a run is reproducible. The order inside an epoch is still the only randomness besides the initial weights.
- Validation is a fixed split of the last samples, not a random one. `history.csv` holds losses and the validation accuracy; the train accuracy is only printed once at the end of a run.

## Next steps

- [x] training driven by the config file (epochs, batch size, seed) with the loss logged to CSV;
- [x] validation split and test loss in the history;
- [x] logged epoch loss is the mean over the epoch's samples;
- [x] a multi-class example config (softmax + `sparse_categorical_crossentropy`) with its own demo data (`clusters.yaml`); shuffling between epochs;
- [x] comparison with an equivalent PyTorch implementation on MNIST (same init, same seed): `max |diff| = 3.31e-04` over 15 epochs;
- [x] MNIST with a dense network from scratch, with a target accuracy written down before the run (97.78 % validation);
- [x] `v0.1` tag.

## Context

This repo is the "from scratch" building block of the 2026-2027 ML plan: the next phases move on to vision (CNNs), MLOps, then a full end-to-end capstone. Every experiment gets a hypothesis written before, a one-line result after, and a seed.
