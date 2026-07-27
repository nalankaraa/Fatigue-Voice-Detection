import numpy as np
from transformers import TrainerCallback


class LossHistoryCallback(TrainerCallback):
    def __init__(self) -> None:
        self.train_losses: list[float] = []
        self.eval_losses: list[float] = []
        self._train_loss_accum: list[float] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return

        if "loss" in logs:
            self._train_loss_accum.append(float(logs["loss"]))

        if "eval_loss" in logs:
            if self._train_loss_accum:
                self.train_losses.append(float(np.mean(self._train_loss_accum)))
                self._train_loss_accum = []
            self.eval_losses.append(float(logs["eval_loss"]))
