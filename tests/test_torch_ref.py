"""The PyTorch reference must match the NumPy model: same weights, same batches, same losses."""

import csv
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from benchmarks.torch_ref import (  # noqa: E402
    TorchModel,
    copy_weights_from,
    ds_to_tensor,
    load_checkpoint,
)
from ml_from_scratch.dataset import split_batch  # noqa: E402
from ml_from_scratch.model import Model  # noqa: E402

XOR_X = np.array([[0, 1, 0, 1], [0, 0, 1, 1]], dtype=float)
XOR_Y = np.array([[0, 1, 1, 0]], dtype=float)
CLUSTER_X = np.array([[0.0, 0.1, 1.0, 1.1, 0.0, 0.1], [0.0, 0.1, 0.0, 0.1, 1.0, 1.1]])
CLUSTER_Y = np.array([[0, 0, 1, 1, 2, 2]])

CASES = {
    "xor": dict(
        X=XOR_X,
        Y=XOR_Y,
        batch=2,
        loss="binary_crossentropy",
        lr=1.0,
        layers=[{"size": 16, "activation": "relu"}, {"size": 1, "activation": "sigmoid"}],
    ),
    "three_class_softmax": dict(
        X=CLUSTER_X,
        Y=CLUSTER_Y,
        batch=3,
        loss="sparse_categorical_crossentropy",
        lr=0.5,
        layers=[{"size": 8, "activation": "relu"}, {"size": 3, "activation": "softmax"}],
    ),
}


def build(case, seed=0):
    conf = {
        "input_size": 2,
        "loss": case["loss"],
        "learning_rate": case["lr"],
        "layers": case["layers"],
    }
    scratch = Model.from_conf(conf, rng=np.random.default_rng(seed))
    torch_model = TorchModel.from_conf(conf)
    copy_weights_from(scratch, torch_model)
    return conf, scratch, torch_model


def linears(model):
    return [m for m in model.layers if isinstance(m, torch.nn.Linear)]


@pytest.mark.parametrize("name", CASES)
def test_one_epoch_matches_numpy(name):
    case = CASES[name]
    _, scratch, torch_model = build(case)
    ds = split_batch(case["X"], case["Y"], case["batch"])

    loss_np = scratch._train_epoch(ds)
    loss_torch = torch_model._train_epoch(ds_to_tensor(ds))

    assert loss_torch == pytest.approx(loss_np, abs=1e-5)
    params = scratch.params()
    for i, lin in enumerate(linears(torch_model)):
        np.testing.assert_allclose(
            lin.weight.detach().numpy(), params[f"W{i}"], atol=1e-5
        )
        np.testing.assert_allclose(
            lin.bias.detach().numpy(), params[f"b{i}"].ravel(), atol=1e-5
        )


def test_checkpoint_round_trip(tmp_path):
    case = CASES["xor"]
    conf, _, torch_model = build(case)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"model": conf}))
    ds = ds_to_tensor(split_batch(case["X"], case["Y"], case["batch"]))

    torch_model.train(ds, [], 2, tmp_path)

    loaded, epoch, loss = load_checkpoint(tmp_path, "last.pt")
    rows = list(csv.DictReader((tmp_path / "history.csv").open()))
    assert epoch == 2
    assert loss == pytest.approx(float(rows[-1]["train_loss"]))
    for key, value in torch_model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)


def test_epoch_loss_is_weighted_by_samples_with_uneven_batches():
    # 6 points in batches of 4 and 2: an unweighted mean of batch losses would differ.
    X3, Y3 = CLUSTER_X, CLUSTER_Y
    conf = {
        "input_size": 2,
        "loss": "sparse_categorical_crossentropy",
        "learning_rate": 0.5,
        "layers": CASES["three_class_softmax"]["layers"],
    }
    scratch = Model.from_conf(conf, rng=np.random.default_rng(1))
    torch_model = TorchModel.from_conf(conf)
    copy_weights_from(scratch, torch_model)
    ds = split_batch(X3, Y3, 4)
    assert [x.shape[1] for x, _ in ds] == [4, 2]

    assert torch_model._train_epoch(ds_to_tensor(ds)) == pytest.approx(
        scratch._train_epoch(ds), abs=1e-5
    )


def test_copy_weights_gives_the_same_forward_pass():
    case = CASES["xor"]
    _, scratch, torch_model = build(case, seed=3)
    x = XOR_X
    expected = scratch._forward(x)
    with torch.no_grad():
        got = torch_model.forward(torch.from_numpy(x.T).float()).numpy().T
    np.testing.assert_allclose(got, expected, atol=1e-6)


def test_softmax_output_is_logits_and_probabilities_match_numpy():
    _, scratch, torch_model = build(CASES["three_class_softmax"], seed=4)
    expected = scratch._forward(CLUSTER_X)
    with torch.no_grad():
        logits = torch_model.forward(torch.from_numpy(CLUSTER_X.T).float())
    probs = torch.softmax(logits, dim=1).numpy().T
    np.testing.assert_allclose(probs, expected, atol=1e-6)


def test_softmax_in_a_hidden_layer_is_rejected():
    with pytest.raises(ValueError, match="output layer"):
        TorchModel(2, [(3, "softmax"), (1, "sigmoid")], "binary_crossentropy", 0.1)


def test_unknown_activation_and_loss_are_rejected():
    with pytest.raises(ValueError, match="activation"):
        TorchModel(2, [(3, "tanh")], "binary_crossentropy", 0.1)
    with pytest.raises(ValueError, match="Given loss"):
        TorchModel(2, [(1, "sigmoid")], "mse", 0.1)


def test_load_checkpoint_default_reads_best_pt(tmp_path):
    case = CASES["xor"]
    conf, _, torch_model = build(case)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"model": conf}))
    ds = ds_to_tensor(split_batch(case["X"], case["Y"], case["batch"]))
    torch_model.train(ds, [], 3, tmp_path)

    loaded, epoch, _ = load_checkpoint(tmp_path)

    assert 1 <= epoch <= 3
    assert (tmp_path / "best.pt").exists()
    for key, value in loaded.state_dict().items():
        assert value.shape == torch_model.state_dict()[key].shape


def test_compare_prints_a_table_with_matching_losses(tmp_path, capsys):
    from benchmarks.run import compare

    example = tmp_path / "example.yaml"
    raw = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "example.yaml").read_text()
    )
    raw["epochs"] = 5
    example.write_text(yaml.safe_dump(raw))

    compare(str(example))
    lines = capsys.readouterr().out.strip().splitlines()

    assert lines[0].split() == ["epoch", "scratch", "torch", "|diff|"]
    assert [int(line.split()[0]) for line in lines[1:6]] == [1, 2, 3, 4, 5]
    worst = float(lines[-1].rsplit(":", 1)[1])
    assert worst < 1e-5
