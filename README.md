# ml-from-scratch

A dense neural network written by hand in NumPy: forward pass, backpropagation and gradient descent, no framework. The point is not performance but watching every gradient go by.

**Status**: work in progress (started 17/11/2026, phase 0 of the 2026-2027 ML plan). What exists today: a fully connected MLP built from a YAML config, ReLU in the hidden layers, sigmoid at the output, binary cross-entropy, gradient descent (full batch or mini-batch), and a test suite that checks the gradients numerically. The demo learns XOR.

## Why this repo

Write the algorithm before calling the library. A neural network fits in about a hundred lines of NumPy; once you have written the backward pass by hand and checked it numerically, PyTorch's `nn.Linear` has no secrets left.

Phase goal: a clean, tested v0.1 before 20 December 2026.

## What works

- Architecture from `example.yaml`: input size, then a list of `(size, activation)` layers;
- He initialisation (normal, standard deviation `sqrt(2 / n_in)`);
- forward pass for any number of layers, including a single layer (logistic regression);
- ReLU for hidden layers, sigmoid for the output layer;
- mean binary cross-entropy, with `eps = 1e-7` clipping to avoid `log(0)`;
- full backpropagation: output `dZ = (ŷ - y) / m`, then layer by layer upwards;
- gradient descent update of weights and biases, full batch or mini-batch (`batch_size`: consecutive slices, no shuffling);
- epochs, batch size and seed read from the config;
- per-run log: `runs/<timestamp>/config.yaml` and `history.csv` (loss per epoch);
- XOR learned with the example config (2 inputs, 16 ReLU hidden units, 1 sigmoid output);
- categorical cross-entropy (`categorical_logloss`) for a softmax output: forward gives columns summing to 1, and `backward` matches finite differences of the loss on a 3-class model.

Only ReLU has a hidden-layer derivative.

## Requirements and install

Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Dependencies: NumPy, PyYAML (config loading) and tqdm (progress bar). pytest is a dev dependency.

## Configuration

The architecture, learning rate, training loop and seed live in `example.yaml`:

```yaml
model:
  input_size: 2
  loss: logloss
  learning_rate: 1
  layers:
    - size: 16
      activation: relu
    - size: 1
      activation: sigmoid
epoch: 500
batch_size: 3
seed: 42
```

`epoch` is required. `batch_size` is optional: without it, each epoch makes one update on the full dataset. `seed` defaults to 42.

Accepted activations: `relu`, `sigmoid`, `softmax`. Only `relu` has a hidden-layer derivative, so it is the only activation that trains in a hidden layer; `softmax` is meant for a multi-class output layer. Accepted losses: `logloss` (binary cross-entropy, with `sigmoid`) and `categorical_logloss` (with `softmax`, one-hot labels).

## Run the demo

Run from the repository root, because the config path is relative:

```bash
uv run python -m ml_from_scratch.main
```

`main.py` loads `./example.yaml` (or the config path given as argument), trains on the four XOR points for `epoch` epochs with `batch_size` points per update (so the example config makes two updates per epoch) and shows the loss in a progress bar. Each run is written to `runs/<timestamp>/`.

```python
X = [[0, 1, 0, 1],
     [0, 0, 1, 1]]
y = [[0, 1, 1, 0]]
```

## Tests

```bash
uv run pytest
```

The suite (66 tests) covers:

- `test_activations.py`: ReLU, its derivative, sigmoid and softmax, including the overflow case;
- `test_model.py`: weight and bias shapes, YAML loading (binary and categorical configs), single-layer and softmax forward passes, input and config validation, including the loss/activation pairing rules (no relu output, softmax only with `categorical_logloss`, sigmoid only with `logloss`);
- `test_forward_update.py`: forward pass against a NumPy reference, and the SGD update;
- `test_gradients.py`: `backward` against central finite differences for every parameter, for 1 to 4 layers, plus shape checks and error paths (including softmax in a hidden layer), and a 3-output softmax model checked numerically with `categorical_logloss`;
- `test_loss.py`: binary cross-entropy values, batch mean, saturation and shape errors; categorical cross-entropy value, saturation and shape error;
- `test_config.py`: `load_config` reads `epoch` and `batch_size`, and rejects a config without `epoch`;
- `test_train.py`: XOR is learned with the example config, training lowers the loss (full batch and mini-batch), `train` writes `config.yaml` and `history.csv` to a run directory, and a 3-class softmax model learns three clusters.

`conftest.py` runs every test in a temporary directory, so the `runs/` logs stay out of the repo.

## How it works

**Forward pass.** For each layer:

$$z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = \mathrm{ReLU}(z^{(l)})$$

and at the output $\hat{y} = \sigma(z^{(L)})$. Intermediate activations are cached: the backward pass needs them.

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
| `ml_from_scratch/model.py` | `Model`: config validation, initialisation, `from_yaml`, `forward`, `calc_loss`, `backward`, `update`, `train` (epoch and mini-batch loop with a tqdm progress bar), `log_run`; activation and loss tables |
| `ml_from_scratch/config.py` | `load_config`: reads `epoch` and `batch_size` next to the model |
| `ml_from_scratch/main.py` | XOR demo: data and training run |
| `example.yaml` | model config: input size, loss, learning rate, layers |
| `tests/` | pytest suite (see above), with `conftest.py` |
| `pyproject.toml` | project metadata, dependencies, pytest settings |

## Known limitations

- The output layer is assumed to be sigmoid + `logloss`, or softmax + `categorical_logloss`: `backward` uses `ŷ - y` there without checking the activation or the loss. Any other pairing gives wrong gradients silently.
- Hidden layers need a derivative in `ACTIVATION_DERIVATIVES`, so only ReLU works there today; `sigmoid` or `softmax` in a hidden layer raises an error in `backward`.
- No regression. Softmax models are trained by `train` only through the loss named in the config; no example config or demo uses softmax yet.
- Mini-batches are consecutive slices in the order given: there is no shuffling between epochs.
- With `batch_size`, `train` makes one update per batch, and the epoch loss it logs is the sum of the batch losses (each one a mean over its batch), not the mean over the whole dataset.
- No weight saving, no validation split, no accuracy: `history.csv` only holds the loss per epoch.
- Two runs started within the same second share a `runs/<timestamp>/` name, and the second one fails with `FileExistsError`.

## Next steps

- [x] training driven by the config file (epochs, batch size, seed) with the loss logged to CSV;
- [ ] a multi-class example config (softmax + `categorical_logloss`) with its own demo data; shuffling between epochs;
- [ ] comparison with an equivalent PyTorch implementation (same init, same seed);
- [ ] MNIST with a dense network from scratch, with a target accuracy written down before the run;
- [ ] `v0.1` tag.

## Context

This repo is the "from scratch" building block of the 2026-2027 ML plan: the next phases move on to vision (CNNs), MLOps, then a full end-to-end capstone. Every experiment gets a hypothesis written before, a one-line result after, and a seed.
