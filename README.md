# ml-from-scratch

A dense neural network written by hand in NumPy: forward pass, backpropagation and gradient descent, no framework. The point is not performance but watching every gradient go by.

**Status**: work in progress (started 17/11/2026, phase 0 of the 2026-2027 ML plan). What exists today: a fully connected MLP built from a YAML config, ReLU in the hidden layers, sigmoid at the output, binary cross-entropy, full-batch gradient descent, and a test suite that checks the gradients numerically. The demo learns XOR.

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
- SGD update of weights and biases;
- XOR learned with 2 inputs, 3 hidden units and 1 output (the example config uses 16 hidden units).

Softmax exists as a function, but there is no backward path for it yet, and only ReLU has a hidden-layer derivative.

## Requirements and install

Python ≥ 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Dependencies: NumPy, PyYAML (config loading) and tqdm (progress bar). pytest is a dev dependency.

## Configuration

The architecture and learning rate live in `example.yaml`:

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
```

Accepted activations: `relu`, `sigmoid`, `softmax` (forward only, see above). Accepted loss: `logloss`.

## Run the demo

Run from the repository root, because the config path is relative:

```bash
uv run python -m ml_from_scratch.main
```

`main.py` loads `./example.yaml`, seeds NumPy at 42, trains for 500 full-batch iterations on the four XOR points and shows the loss in a progress bar. Batch and epochs are set in code, not in the config.

```python
X = [[0, 1, 0, 1],
     [0, 0, 1, 1]]
y = [[0, 1, 1, 0]]
```

## Tests

```bash
uv run pytest
```

The suite (51 tests) covers:

- `test_activations.py`: ReLU, its derivative, sigmoid and softmax, including the overflow case;
- `test_model.py`: weight and bias shapes, YAML loading, single-layer forward pass, input and config validation;
- `test_forward_update.py`: forward pass against a NumPy reference, and the SGD update;
- `test_gradients.py`: `backward` against central finite differences for every parameter, for 1 to 4 layers, plus shape checks and error paths;
- `test_loss.py`: binary cross-entropy values, batch mean, saturation and shape errors;
- `test_train.py`: XOR is learned with the example config, and training lowers the loss.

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
| `ml_from_scratch/model.py` | `Model`: config validation, initialisation, `from_yaml`, `forward`, `calc_loss`, `backward`, `update`; activation and loss tables |
| `ml_from_scratch/train.py` | `train`: full-batch loop with a tqdm progress bar |
| `ml_from_scratch/main.py` | XOR demo: data, seed, training run |
| `example.yaml` | model config: input size, loss, learning rate, layers |
| `tests/` | pytest suite (see above) |
| `pyproject.toml` | project metadata, dependencies, pytest settings |

## Known limitations

- The output layer is assumed to be sigmoid with binary cross-entropy: `backward` uses `ŷ - y` there without checking the activation. Other output activations would give wrong gradients silently.
- Hidden layers need a derivative in `ACTIVATION_DERIVATIVES`, so only ReLU works there today; `sigmoid` in a hidden layer raises an error in `backward`.
- Sigmoid + binary cross-entropy only: no multi-class softmax, no regression.
- Full batch only: there is no shuffling and no mini-batch loop.
- No weight saving, no validation split, no metrics file.
- Batch size, epochs and seed are in code (`main.py`), not in the config.

## Next steps

- [ ] `train.py` driven by the config file (batch, epochs, seed) with metrics logged to CSV;
- [ ] softmax + cross-entropy with its backward path, mini-batches with shuffling;
- [ ] comparison with an equivalent PyTorch implementation (same init, same seed);
- [ ] MNIST with a dense network from scratch, with a target accuracy written down before the run;
- [ ] `v0.1` tag.

## Context

This repo is the "from scratch" building block of the 2026-2027 ML plan: the next phases move on to vision (CNNs), MLOps, then a full end-to-end capstone. Every experiment gets a hypothesis written before, a one-line result after, and a seed.
