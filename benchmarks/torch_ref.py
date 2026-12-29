import torch, csv, time, os, yaml, shutil
import numpy as np
from pathlib import Path
from tqdm import trange
from typing import List, Tuple, Dict, Callable, Any
from ml_from_scratch.config import load_config, copy_config
from ml_from_scratch.dataset import Dataset
from ml_from_scratch.log import init_log, write_head, write_line, now

TorchDataset = List[Tuple[torch.Tensor, torch.Tensor]]


def _replace_with_retry(src, dst, tries: int = 10):
    for i in range(tries):
        try:
            return os.replace(src, dst)
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.05 * (i + 1))


ACTIVATIONS = {
    "relu": torch.nn.ReLU,
    "sigmoid": torch.nn.Sigmoid,
    "softmax": torch.nn.Identity,
}
LOSSES: Dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "binary_crossentropy": torch.nn.BCELoss(),
    "sparse_categorical_crossentropy": torch.nn.CrossEntropyLoss(),
}


def ds_to_tensor(ds: Dataset) -> TorchDataset:
    res = []
    for _X, _y in ds:
        res.append((torch.from_numpy(_X.T).float(), torch.from_numpy(_y.T).float()))

    return res


class TorchModel(torch.nn.Module):

    def __init__(
        self,
        input_size: int,
        layers: List[Tuple[int, str]],
        loss: str,
        learning_rate: float,
    ):
        super().__init__()

        for i in range(len(layers)):
            if ACTIVATIONS.get(layers[i][1]) is None:
                raise ValueError(
                    f"The {i}th activation does not exist : "
                    f'got "{layers[i][1]}", excpected in '
                    f'[{" ".join(ACTIVATIONS.keys())}]'
                )
            if layers[i][1] == "softmax" and i != len(layers) - 1:
                raise ValueError("softmax is only supported on the output layer.")

        self.lr = learning_rate

        self.loss: Callable[[torch.Tensor, torch.Tensor], float] = LOSSES.get(loss)
        if self.loss is None:
            raise ValueError(
                f'Given loss not found: got "{loss}", '
                f'expected in [{" ".join(LOSSES.keys())}].'
            )

        in_size = input_size
        self.layers = torch.nn.ModuleList()

        for size, activation in layers:

            self.layers.append(torch.nn.Linear(in_size, size))
            self.layers.append(ACTIVATIONS.get(activation)())

            in_size = size

        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.lr)

    @staticmethod
    def from_conf(data: Dict) -> TorchModel:

        input_size = data["input_size"]
        loss = data["loss"]
        learning_rate = data["learning_rate"]
        layers = []

        for layer in data["layers"]:
            layers.append((layer["size"], layer["activation"]))

        return TorchModel(
            input_size=input_size,
            layers=layers,
            loss=loss,
            learning_rate=learning_rate,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        for layer in self.layers:

            x = layer(x)

        return x

    def calc_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        if isinstance(self.loss, torch.nn.CrossEntropyLoss):
            # CrossEntropyLoss takes class indices of shape (batch,), not float (batch, 1).
            y_true = y_true.reshape(-1).long()
        return self.loss(y_pred, y_true)

    def _train_epoch(self, ds: TorchDataset) -> float:
        weighted_loss = 0.0
        samples = 0

        for _X, _y in ds:
            n = _y.shape[0]

            self.optimizer.zero_grad()
            y_pred = self.forward(_X)
            loss = self.calc_loss(y_pred, _y)
            loss.backward()
            self.optimizer.step()

            weighted_loss += loss.item() * n
            samples += n

        return weighted_loss / samples

    def _evaluate(self, ds: TorchDataset) -> float:
        weighted_loss = 0.0
        samples = 0

        for _X, _y in ds:
            n = _y.shape[0]

            y_pred = self.forward(_X)
            loss = self.calc_loss(y_pred, _y)

            weighted_loss += loss.item() * n
            samples += n

        return weighted_loss / samples

    def _save_checkpoint(self, path: str, **meta):
        tmp = str(path) + ".tmp.pt"
        torch.save({"state_dict": self.state_dict(), **meta}, tmp)
        _replace_with_retry(tmp, path)

    def train(
        self,
        train_ds: Dataset,
        test_ds: Dataset,
        epochs: int,
        run_dir: Path,
    ):
        if len(train_ds) == 0:
            raise ValueError("Train dataset is empty.")

        best = float("inf")
        last: Dict[str, Any] = {}

        with open(run_dir / "history.csv", "w") as file:
            writer = csv.writer(file, lineterminator="\n")
            headers = ["epoch", "train_loss", "lr", "train_s", "total_s", "finished_at"]
            if test_ds:
                headers += ["test_loss", "test_s"]
            write_head(writer, headers)

            tr = trange(epochs)
            start_total = time.time()
            for epoch in tr:

                start = time.time()
                train_loss = self._train_epoch(train_ds)
                train_s = time.time() - start

                metrics = {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "lr": self.lr,
                    "train_s": train_s,
                }
                last = {"epoch": epoch + 1, "train_loss": train_loss}

                if test_ds:
                    start = time.time()
                    test_loss = self._evaluate(test_ds)
                    test_s = time.time() - start

                    metrics.update({"test_loss": test_loss, "test_s": test_s})
                    last["test_loss"] = test_loss
                    score = test_loss
                else:
                    score = train_loss

                metrics.update(
                    {"total_s": time.time() - start_total, "finished_at": now(True)}
                )

                if score < best - 1e-6:
                    best = score
                    self._save_checkpoint(run_dir / "best.pt", **last)

                write_line(writer, metrics)

                tr.set_description("Epoch %i" % (epoch + 1))
                if test_ds:
                    tr.set_postfix(loss=train_loss, test_loss=test_loss)
                else:
                    tr.set_postfix(loss=train_loss)

        if last:
            self._save_checkpoint(run_dir / "last.pt", **last)


def load_checkpoint(
    run_dir: Path, name: str = "best.pt"
) -> Tuple[TorchModel, int, float]:
    with open(run_dir / "config.yaml") as file:
        cfg = yaml.safe_load(file)
    model = TorchModel.from_conf(cfg["model"])

    ckpt = torch.load(run_dir / name, map_location="cpu")
    epoch = int(ckpt["epoch"])
    key = "test_loss" if "test_loss" in ckpt else "train_loss"
    loss = float(ckpt[key])

    model.load_state_dict(ckpt["state_dict"])

    return model, epoch, loss


def copy_weights_from(scratch, model: TorchModel):
    """Load the NumPy Model's W/b into this TorchModel, so both start from the same weights."""
    linears = [m for m in model.layers if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for i, lin in enumerate(linears):
            lin.weight.copy_(torch.from_numpy(scratch.weights[i]).float())
            lin.bias.copy_(torch.from_numpy(scratch.bias[i].ravel()).float())


def run_torch(config_file: str):
    data, train_ds, test_ds, epoch, seed = load_config(config_file)

    torch.manual_seed(seed)

    model = TorchModel.from_conf(data["model"])

    train_ds = ds_to_tensor(train_ds)
    test_ds = ds_to_tensor(test_ds)

    run_dir = init_log(torch=__import__("torch").__version__)
    copy_config(config_file, run_dir / "config.yaml")

    try:
        model.train(train_ds, test_ds, epoch, run_dir)
    except Exception as e:
        shutil.rmtree(run_dir)
        raise e

    print(f"Log write at {run_dir}")
    return run_dir
