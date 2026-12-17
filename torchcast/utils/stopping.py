import warnings
from typing import Optional, Collection, Union, Iterable

import torch


class Stopping:
    """
    The convergence rules for a state-space model's ``fit()``. Pass one (or a dict of its arguments) as
    ``fit(stopping=...)``.

    Training stops once the monitored values (the loss, the parameters, or both) have changed by less than
    ``abstol`` for ``patience`` iterations in a row, or after ``max_iter`` iterations.

    :param abstol: The largest absolute change that counts as converged.
    :param patience: How many iterations in a row the monitored values must change less than ``abstol``.
    :param monitor_loss: Whether to monitor the loss.
    :param monitor_params: Whether to monitor the parameters. ``True`` monitors all of them. You can also pass a list
     of parameter names, or a function that takes a parameter's name and returns whether to monitor it.
    :param max_iter: The number of iterations after which training stops, converged or not.
    :param module: The module whose parameters are being optimized. Required if ``monitor_params`` isn't ``False``.
    """

    def __init__(self,
                 abstol: float = .0001,
                 patience: int = 2,
                 monitor_loss: bool = True,
                 monitor_params: Union[bool, Collection[str], callable] = False,
                 max_iter: int = 300,
                 module: Optional[torch.nn.Module] = None):

        if not monitor_loss and not monitor_params:
            raise ValueError("At least one of `monitor_loss` or `monitor_params` must be True")
        self.monitor_loss = monitor_loss
        self.monitor_params = monitor_params
        self.abstol = abstol
        self.patience = patience
        self.max_iter = max_iter

        self.module = None
        self.values = None
        self._patience_counter = None
        self.last_change = None
        self.reset(module)

    def reset(self, module: Optional[torch.nn.Module] = None):
        self.module = module
        self.values = []
        self._patience_counter = 0
        self.last_change = float('nan')

    @property
    def convergence(self) -> str:
        return '{:.4}/{}'.format(self.last_change, self.abstol)

    @torch.inference_mode()
    def _get_new_values(self, loss: Optional[float]) -> torch.Tensor:
        flat = []

        if self.monitor_params:
            for p in self._get_module_params():
                flat.append(p.view(-1).cpu())

        if self.monitor_loss:
            flat.append(torch.as_tensor([loss]))

        return torch.cat(flat)

    def _get_module_params(self) -> Iterable[torch.Tensor]:
        assert self.module is not None
        module_parameters = {nm: p for nm, p in self.module.named_parameters() if p.requires_grad}

        assert self.monitor_params  # only called this method if truth-y
        if self.monitor_params is True:
            monitor_params = list(module_parameters)
        elif callable(self.monitor_params):
            monitor_params = [nm for nm in module_parameters if self.monitor_params(nm)]
        else:  # a list:
            monitor_params = self.monitor_params

        for nm in monitor_params:
            yield module_parameters[nm]

    @property
    def epoch(self) -> int:
        return len(self.values)

    @torch.inference_mode()
    def __call__(self, loss: Optional[float]) -> bool:
        self.values.append(self._get_new_values(loss))
        if len(self.values) == 1:
            return False

        abs_changes = (self.values[-1] - self.values[-2]).abs()
        self.last_change = abs_changes.max()
        if self.last_change > self.abstol:
            self._patience_counter = 0
            return False

        self._patience_counter += 1
        converged = self._patience_counter >= self.patience
        if converged:
            return True

        if len(self.values) >= self.max_iter:
            warnings.warn(f"Max iters ({self.max_iter}) reached")
            return True

        return False
