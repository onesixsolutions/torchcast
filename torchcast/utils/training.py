"""
Simple training loops for PyTorch models, including torchcast's models when the data are too big for
``StateSpaceModel.fit()``. There are also trainers for neural networks that embed predictors (e.g. complex seasonal
patterns) into a few dimensions, for use in a state-space model.

These are meant for quick development. In more complex settings, tools like PyTorch Lightning may serve you better.
"""
import warnings
from itertools import zip_longest

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import Optimizer
import torch.nn as nn
from typing import Generator, Union, Type, Sequence, Tuple, Dict, Optional, Callable, Any

from tqdm.auto import tqdm

from torchcast.internals.utils import chunk_grouped_data
from torchcast.state_space import Predictions
from torchcast.utils import TimeSeriesDataset
from torchcast.utils.features import fourier_model_mat


class BaseTrainer:
    _device = None

    def __init__(self,
                 module: nn.Module,
                 optimizer: Union[Optimizer, Type[Optimizer]] = torch.optim.Adam):
        self.module = module
        if isinstance(optimizer, type):
            optimizer = optimizer([p for p in module.parameters() if p.requires_grad])
        self.optimizer = optimizer

        self.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

        self.epoch = 0

    def to(self, device) -> 'BaseTrainer':
        self.module.to(device)
        self._device = device
        return self

    def _get_closure(self, batch: Any, forward_kwargs: dict) -> Callable:
        raise NotImplementedError

    def _get_batch_numel(self, batch: Any) -> int:
        raise NotImplementedError

    def __call__(self,
                 dataloader: DataLoader,
                 prog: bool = True,
                 forward_kwargs: dict = None) -> Generator[float, None, None]:
        forward_kwargs = forward_kwargs or {}
        if prog:
            prog = tqdm(total=len(dataloader))

        self.module.train()
        while True:
            self.epoch += 1
            epoch_loss = 0.
            n = 0
            try:
                for batch in dataloader:
                    closure = self._get_closure(batch, forward_kwargs)
                    loss = self.optimizer.step(closure)
                    batch_n = self._get_batch_numel(batch)
                    epoch_loss += (loss.item() * batch_n)
                    n += batch_n
                    if prog:
                        prog.update()
                        prog.set_description(f'Epoch {self.epoch}')
            except KeyboardInterrupt:
                if prog:
                    prog.close()
                break
            finally:
                prog.reset()

            yield epoch_loss / n

        if prog:
            prog.close()


class SimpleTrainer(BaseTrainer):
    """
    A trainer for an ordinary ``nn.Module`` (not a state-space model), on batches of ``(inputs, targets)``. It's
    meant for quick development; in more complex settings, tools like PyTorch Lightning may serve you better.

    Usage:

    .. code-block:: python

        dataloader = DataLoader(my_data, batch_size=32)
        trainer = SimpleTrainer(module=nn.Linear(10, 1))
        for loss in trainer(dataloader):
            # log the loss, early-stopping, etc.

    """
    _warned = False

    def __init__(self,
                 module: nn.Module,
                 optimizer: Union[Optimizer, Type[Optimizer]] = torch.optim.Adam,
                 loss_fn: Callable = torch.nn.MSELoss()):
        self.loss_fn = loss_fn
        super().__init__(module=module, optimizer=optimizer)

    def _get_closure(self, batch: Dataset, forward_kwargs: dict) -> Callable:
        inputs, targets, *_other = batch
        if len(_other) and not self._warned:
            warnings.warn("Ignoring additional tensors in batch.")
            self._warned = True
        inputs, targets = inputs.to(self._device), targets.to(self._device)

        def closure():
            self.optimizer.zero_grad()
            outputs = self.module(inputs, **forward_kwargs)
            loss = self.loss_fn(outputs, targets)
            loss.backward()
            return loss

        return closure

    def _get_batch_numel(self, batch: Dataset) -> int:
        if getattr(self.loss_fn, 'reduction', 'mean') != 'mean':
            raise RuntimeError("Can't handle loss functions with `reduction` other than 'mean'")
        return len(batch)


class StateSpaceTrainer(BaseTrainer):
    """
    A trainer for a :class:`torchcast.state_space.StateSpaceModel` in batches, for data too large for
    ``StateSpaceModel.fit()``. It iterates over a :class:`torchcast.utils.TimeSeriesDataLoader`.

    Usage:

    .. code-block:: python

        from torchcast.kalman_filter import KalmanFilter
        from torchcast.utils import TimeSeriesDataLoader
        from torchcast.process import LocalTrend

        my_dl = TimeSeriesDataLoader.from_dataframe(
            my_df, group_colname='group', time_colname='time', dt_unit='h', measure_colnames=['y'], batch_size=50
        )
        my_model = KalmanFilter(measures=['y'], processes=[LocalTrend(id='trend')])
        my_trainer = StateSpaceTrainer(module=my_model)
        for loss in my_trainer(my_dl, forward_kwargs={'n_step' : 14*7*24, 'every_step' : False}):
            # log the loss, early-stopping, etc.


    :param module: A ``StateSpaceModel`` instance (e.g. ``KalmanFilter`` or ``ExpSmoother``).
    :param dataset_to_kwargs: How to turn a batch's extra tensors into keyword-arguments for the model's
     ``forward()``. Pass a list of names, one for each tensor after the first. Or pass a function that takes the
     :class:`torchcast.utils.TimeSeriesDataset` and returns a dictionary of keyword-arguments. By default, a second
     tensor is passed as ``X``.
    :param optimizer: An optimizer, or an optimizer class to instantiate. Default is :class:`torch.optim.Adam`.
    """

    def __init__(self,
                 module: nn.Module,
                 dataset_to_kwargs: Optional[Union[Sequence[str], Callable[[TimeSeriesDataset], dict]]] = None,
                 optimizer: Union[Optimizer, Type[Optimizer]] = torch.optim.Adam):

        self.dataset_to_kwargs = dataset_to_kwargs
        super().__init__(module=module, optimizer=optimizer)

    def get_loss(self, pred: Predictions, y: torch.Tensor) -> torch.Tensor:
        return -pred.log_prob(y).mean()

    def _batch_to_args(self, batch: TimeSeriesDataset) -> Tuple[torch.Tensor, dict]:
        batch = batch.to(self._device)
        y = batch.tensors[0]

        if callable(self.dataset_to_kwargs):
            kwargs = self.dataset_to_kwargs(batch)
        else:
            if self.dataset_to_kwargs is None:
                self.dataset_to_kwargs = ['X'] if len(batch.tensors) > 1 else []

            kwargs = {}
            for i, (k, t) in enumerate(zip_longest(self.dataset_to_kwargs, batch.tensors[1:])):
                if k is None:
                    raise RuntimeError(
                        f"Found element-{i + 1} of the dataset.tensors, but `dataset_to_kwargs` doesn't have enough "
                        f"elements: {self.dataset_to_kwargs}"
                    )
                if t is None:
                    raise RuntimeError(
                        f"Found element-{i} of `dataset_to_kwargs`, but `dataset.tensors` doesn't have enough "
                        f"elements: {batch}"
                    )
                kwargs[k] = t
        return y, kwargs

    def _get_closure(self, batch: TimeSeriesDataset, forward_kwargs: dict) -> Callable:

        def closure():
            # we call _batch_to_args from inside the closure in case `dataset_to_kwargs` is callable & involves grad.
            # only scenario this would matter is if optimizer is LBFGS (or another custom optimizer that calls closure
            # multiple times per step), in which case grad from callable would be lost after the first step.
            y, kwargs = self._batch_to_args(batch)
            kwargs.update(forward_kwargs)
            self.optimizer.zero_grad()
            pred = self.module(y, **kwargs)
            loss = self.get_loss(pred, y)
            loss.backward()
            return loss

        return closure

    def _get_batch_numel(self, batch: Any) -> int:
        return batch.tensors[0].numel()


_warn_once = {}


def _default_getX(batch: TimeSeriesDataset) -> torch.Tensor:
    _, origX, *_other = batch.tensors
    if len(_other) and not _warn_once.get('warned', False):
        warnings.warn("Ignoring additional tensors in batch.")
        _warn_once['warned'] = True
    return origX


class ModelMatEmbeddingsTrainer(BaseTrainer):
    """
    A trainer for a module that embeds many predictors into a few dimensions, so that a linear model of the
    embedding predicts the target well. State-space models are linear in their predictors, so such an embedding can
    then be their predictors.

    During training, we fit a separate least-squares regression of the target on the embedding for each group, and
    the loss is that regression's prediction error.

    :param module: A ``torch.nn.Module`` that takes a model-matrix and returns a lower-dimensional embedding.
    :param loss_fn: A loss function. Default is :class:`torch.nn.MSELoss`.
    :param getX: A function that takes a :class:`torchcast.utils.TimeSeriesDataset` and returns the model-matrix to
     pass to ``module``. By default, the batch's second tensor.
    """

    def __init__(self,
                 module: nn.Module,
                 loss_fn: Callable = torch.nn.MSELoss(),
                 getX: Optional[Callable[[TimeSeriesDataset], torch.Tensor]] = None,
                 **kwargs):

        super().__init__(module=module, **kwargs)
        self.loss_fn = loss_fn
        self._warned = False
        self._getX = getX or _default_getX

    def get_loss(self, predictions: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        nan_mask = torch.isnan(y)
        return self.loss_fn(predictions[~nan_mask], y[~nan_mask])

    def _getXy(self, batch: TimeSeriesDataset) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = batch.to(self._device)
        y = batch.tensors[0]
        X = self._getX(batch)
        return X, y

    @staticmethod
    def _l2_solve(y: torch.Tensor,
                  X: torch.Tensor,
                  prior_precision: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Fits a least-squares regression of ``y`` on ``X`` for each group, skipping missing values in ``y``.

        :param y: A ``(num_groups, num_timesteps, 1)`` tensor of time-series values.
        :param X: A ``(num_groups, num_timesteps, num_predictors)`` tensor of predictors.
        :param prior_precision: Optionally, a ``(num_predictors, num_predictors)`` penalty matrix (as in ridge
         regression).
        :return: A ``(num_groups, num_predictors, 1)`` tensor of coefficients.
        """

        # handling nans requires flattening + scatter_add:
        num_groups, num_times, num_preds = X.shape
        X = X.view(-1, X.shape[-1])
        y = y.view(-1, y.shape[-1])
        is_valid = ~torch.isnan(y).squeeze()
        group_ids_broad = torch.repeat_interleave(torch.arange(num_groups, device=y.device), num_times)
        X = X[is_valid]
        y = y[is_valid]
        group_ids_broad = group_ids_broad[is_valid]

        # Xty:
        Xty_els = X * y
        Xty = (torch.zeros(num_groups, num_preds, dtype=y.dtype, device=y.device)
               .scatter_add(0, group_ids_broad.unsqueeze(-1).expand_as(Xty_els), Xty_els))

        # XtX:
        XtX = torch.stack([Xg.t() @ Xg for Xg, in chunk_grouped_data(X, group_ids=group_ids_broad.cpu())])
        XtXp = XtX
        if prior_precision is not None:
            if prior_precision.shape != (num_preds, num_preds):
                raise ValueError(f"prior_precision must have shape ({num_preds}, {num_preds}), but got shape "
                                 f"{prior_precision.shape} (did you remember bias?)")
            XtXp = XtXp + prior_precision

        return torch.linalg.solve(XtXp, Xty.unsqueeze(-1))

    @classmethod
    def _solve_and_predict(cls,
                           y: torch.Tensor,
                           X: torch.Tensor,
                           add_bias: bool = True,
                           prior_precision: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Fits a least-squares regression of ``y`` on ``X`` for each group (see ``_l2_solve``), and returns its
        predictions.

        :param y: A ``(num_groups, num_timesteps, 1)`` tensor of time-series values.
        :param X: A ``(num_groups, num_timesteps, num_predictors)`` tensor of predictors.
        :param add_bias: Whether to add an intercept.
        :param prior_precision: Optionally, a penalty matrix (see ``_l2_solve``).
        :return: A tensor with the same shape as ``y``.
        """
        if add_bias:
            X = torch.cat([torch.ones_like(X[..., :1]), X], -1)
        coefs = cls._l2_solve(y=y, X=X, prior_precision=prior_precision)
        return (coefs.transpose(-1, -2) * X).sum(-1).unsqueeze(-1)

    def _get_closure(self, batch: TimeSeriesDataset, forward_kwargs: dict) -> Callable:
        X, y = self._getXy(batch)

        def closure():
            self.optimizer.zero_grad()
            emb = self.module(X, **forward_kwargs)
            outputs = self._solve_and_predict(y=y, X=emb)  # handles nans
            loss = self.get_loss(outputs, y)
            loss.backward()
            return loss

        return closure

    def _get_batch_numel(self, batch: Any) -> int:
        return batch.tensors[0].numel()

    def predict(self, batch: TimeSeriesDataset) -> torch.Tensor:
        """
        Returns the per-group regression's predictions from the embedding, e.g. to check them during or after
        training. It needs the batch's actual values to fit the regression, so it can't forecast.
        """
        X, y = self._getXy(batch)
        emb = self.module(X)
        return self._solve_and_predict(y=y, X=emb)


class SeasonalEmbeddingsTrainer(ModelMatEmbeddingsTrainer):
    """
    A trainer for a module that embeds complex seasonal patterns (e.g. yearly, weekly and daily cycles) into a few
    dimensions, for use as a state-space model's predictors.

    The module's input is fourier-series features of each timestep's datetime, with ``yearly``, ``weekly`` and
    ``daily`` sine/cosine pairs for those cycles (plus a batch's second tensor, if any). See
    :class:`ModelMatEmbeddingsTrainer` for how it's trained.
    """

    def __init__(self,
                 module: nn.Module,
                 yearly: int,
                 weekly: int,
                 daily: int,
                 other: Sequence[Tuple[np.timedelta64, int]] = (),
                 loss_fn: Callable = torch.nn.MSELoss(),
                 **kwargs):

        super().__init__(module=module, loss_fn=loss_fn, **kwargs)

        self.weekly = weekly
        self.yearly = yearly
        self.daily = daily
        self.other = other

        self._warned = False

    def times_to_arrays(self, times: np.ndarray) -> Dict[str, torch.Tensor]:
        out = {}
        if self.yearly:
            out['yearly'] = torch.as_tensor(fourier_model_mat(times, K=self.yearly, period='yearly'))
        if self.weekly:
            out['weekly'] = torch.as_tensor(fourier_model_mat(times, K=self.weekly, period='weekly'))
        if self.daily:
            out['daily'] = torch.as_tensor(fourier_model_mat(times, K=self.daily, period='daily'))
        for period, k in self.other:
            out[str(period)] = torch.as_tensor(fourier_model_mat(times, K=k, period=period))
        return out

    def times_to_model_mat(self, times: np.ndarray) -> torch.Tensor:
        arrays = list(self.times_to_arrays(times).values())
        return torch.cat(arrays, -1)

    def _getXy(self, batch: TimeSeriesDataset) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = batch.to(self._device)

        y, *_other = batch.tensors
        X = self.times_to_model_mat(batch.times()).to(dtype=y.dtype, device=self._device)

        if len(_other):
            X = torch.cat([X, _other[0]], -1)
        if len(_other) > 1 and not self._warned:
            warnings.warn("Ignoring additional tensors in batch.")
            self._warned = True
        return X, y
