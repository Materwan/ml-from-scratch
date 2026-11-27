from .model import Model
import numpy as np
from tqdm import trange


def train(model: Model, X: np.ndarray, y: np.ndarray, epoch: int):

    tr = trange(epoch)
    for i in tr:

        y_pred = model.forward(X)
        loss = model.calc_loss(y_pred=y_pred, y_true=y)
        dW, db = model.backward(y_pred=y_pred, y_true=y)
        model.update(dW, db)

        tr.set_description("Epoch %i" % (i + 1))
        tr.set_postfix(loss=loss)
