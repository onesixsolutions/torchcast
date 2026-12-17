from typing import Iterator, Optional, Union, Mapping

import torch


class StateTuple:
    """
    The state of a model at a single timestep, with everything needed to continue a forecast from it. For example,
    ``Predictions.get_state_at_times()`` returns one, which you can pass as ``initial_state`` to
    :func:`StateSpaceModel.forward`.

    It always has a ``(num_groups, state_dim)`` mean and a ``(num_groups, state_dim, state_dim)`` covariance. If the
    model has mixture components, it also holds the ``(num_groups, num_combos)`` combo-probabilities
    (``combo_probs``). If the model has ``adaptive_scaling``, it also holds the scaler's state (``scaling``), a dict
    of ``(num_groups, ...)`` tensors that includes the pending ``'multiplier'`` for the next step. Carrying these
    along makes a forecast continued from this state match one made in a single pass.

    It behaves like the tuple ``(mean, cov)`` (e.g. ``mean, cov = state``), so it works anywhere a ``(mean, cov)``
    tuple does.
    """

    def __init__(self,
                 mean: torch.Tensor,
                 cov: torch.Tensor,
                 combo_probs: Optional[torch.Tensor] = None,
                 scaling: Optional[Mapping[str, torch.Tensor]] = None):
        self.mean = mean
        self.cov = cov
        self.combo_probs = combo_probs
        self.scaling = None if scaling is None else dict(scaling)

    def __iter__(self) -> Iterator[torch.Tensor]:
        return iter((self.mean, self.cov))

    def __len__(self) -> int:
        return 2

    def __getitem__(self, item: int) -> torch.Tensor:
        return (self.mean, self.cov)[item]

    def __repr__(self) -> str:
        regimes = '' if self.combo_probs is None else f', combo_probs={tuple(self.combo_probs.shape)}'
        scaling = '' if self.scaling is None else f', scaling={list(self.scaling)}'
        return f'{type(self).__name__}(mean={tuple(self.mean.shape)}, cov={tuple(self.cov.shape)}{regimes}{scaling})'


def _as_state_tuple(x: Union[StateTuple, tuple[torch.Tensor, torch.Tensor]]) -> StateTuple:
    # ``_update_step()`` may return a plain (mean, cov) tuple (e.g. ExpSmoother)
    return x if isinstance(x, StateTuple) else StateTuple(*x)
