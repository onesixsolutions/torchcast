"""
Per-group offsets for mixture components, learned online as the filter runs.
"""
from typing import Optional

import torch
from torch.nn.functional import softplus

#: The columns of an adaptive offset's per-group state: the running estimate, and the posterior weight seen so far.
_RUNNING, _WEIGHT = 0, 1


class AdaptiveOffset(torch.nn.Module):
    """
    Lets each group carry its own offset for a :class:`.MixtureComponent`, learned from that group's own history.
    Pass it as the component's ``adaptive_offset`` (or pass ``adaptive_offset=True`` for the defaults).

    Without it, a component's regime sits at the standard regime's measured-mean plus one learned ``offset`` for every
    group. That's a poor fit when groups' gaps between their usual and their unusual observations differ a lot: a group
    whose modes are much further apart than the shared offset gets a level stuck between its modes, with inflated noise.

    With it, a group's offset is ``offset * multiplier``, and each group's multiplier is a running average of
    ``(y - standard_mean) / offset`` over its observations, weighted by the posterior probability that each one came
    from this component. The average starts at 1 with a prior worth ``prior_obs`` observations, so a group with no
    history uses the global offset, and one with little history is shrunk towards it. The multiplier then goes through
    a softplus link, so it stays above ``min_multiplier``: a group's offset keeps the global offset's sign, and a 'low'
    regime can't flip above the standard one (which would also flip the meaning of the component's predictors). The
    update is elementwise per group, like :class:`.EWMAdaptiveScaler`'s, and adds no Kalman updates.

    The floor guards against a feedback loop. As a group's multiplier shrinks, its two regimes overlap, so the
    posterior can no longer tell them apart and falls back towards the prior probability of this component. Each
    observation near the standard level then counts heavily towards the average, with a reading near zero, which
    shrinks the multiplier further. A long run of observations sitting right on the standard level can push the
    multiplier to about zero this way. After that the component acts as a wider copy of the standard regime, and it
    absorbs genuine jumps in the group's level as outliers. With a floor, a group's gap can't fall below
    ``min_multiplier`` times the global gap.

    :param prior_obs: The prior's strength, in observations: a group's first observation that's surely in this regime
     moves its average ``1 / (1 + prior_obs)`` of the way to its reading.
    :param learn_prior_obs: Whether ``prior_obs`` is learned (on the log scale) or fixed. Default True.
    :param min_alpha: Optional floor on the update weight, so that a long history becomes an exponentially-weighted
     average with a window of about ``1 / min_alpha`` (posterior-weighted) observations, rather than a running mean
     that eventually stops moving. Default None: a running mean.
    :param min_multiplier: The floor on the multiplier, as a fraction of the global offset. The default of 0.5 keeps
     every group's gap at least half the typical group's. Whether that's enough to keep the regimes apart depends on
     how many noise standard deviations the global offset is: if your regimes are poorly separated, raise it. 0 turns
     the floor off (the multiplier then only stays positive).
    :param link_sharpness: The ``beta`` of the softplus link, ``m + (1 - m) * softplus(beta * (x - m) / (1 - m)) /
     beta``, where ``m`` is ``min_multiplier``. Large values make it close to the identity for averages well above the
     floor, and close to a hard clamp; its value at the floor is ``m + (1 - m) * log(2) / beta``. A smooth floor keeps
     gradients flowing for groups near or below it. Default 10.
    :param average: What's averaged. ``'residual'`` (the default) averages the raw readings ``(y - standard_mean) /
     offset`` and applies the link to the result, so a reading at or past the standard regime's mean still counts at
     face value. ``'multiplier'`` applies the link to each reading and averages those.
    """

    def __init__(self,
                 prior_obs: float = 5.,
                 learn_prior_obs: bool = True,
                 min_alpha: Optional[float] = None,
                 min_multiplier: float = .5,
                 link_sharpness: float = 10.,
                 average: str = 'residual'):
        super().__init__()
        if not prior_obs > 0:
            raise ValueError(f"`prior_obs` should be positive, got {prior_obs}.")
        if min_alpha is not None and not 0 < min_alpha < 1:
            raise ValueError(f"`min_alpha` should be between 0 and 1, got {min_alpha}.")
        if not 0 <= min_multiplier < 1:
            raise ValueError(f"`min_multiplier` should be at least 0 and less than 1, got {min_multiplier}.")
        if not link_sharpness > 0:
            raise ValueError(f"`link_sharpness` should be positive, got {link_sharpness}.")
        if average not in ('residual', 'multiplier'):
            raise ValueError(f"`average` should be 'residual' or 'multiplier', got {average!r}.")
        log_prior_obs = torch.log(torch.as_tensor(float(prior_obs), dtype=torch.get_default_dtype()))
        if learn_prior_obs:
            self._log_prior_obs = torch.nn.Parameter(log_prior_obs)
        else:
            self.register_buffer('_log_prior_obs', log_prior_obs)
        self.min_alpha = min_alpha
        self.min_multiplier = float(min_multiplier)
        self.link_sharpness = float(link_sharpness)
        self.average = average

    @property
    def prior_obs(self) -> torch.Tensor:
        return self._log_prior_obs.exp()

    def get_initial_state(self, num_groups: int, like: torch.Tensor) -> torch.Tensor:
        """
        The state of a group with no history: a running average of 1 (the global offset), with no weight seen yet.

        :return: A ``(num_groups, 2)`` tensor: the running average, and the posterior weight seen so far.
        """
        state = torch.zeros((num_groups, 2), dtype=like.dtype, device=like.device)
        state[:, _RUNNING] = 1.
        return state

    def get_multiplier(self, state: torch.Tensor) -> torch.Tensor:
        """
        :param state: A ``(..., 2)`` state (see :func:`get_initial_state`).
        :return: The ``(...)`` multipliers on the component's offset.
        """
        running = state[..., _RUNNING]
        if self.average == 'multiplier':
            return running  # (an average of linked readings and the prior's 1: already above the floor)
        return self._link(running)

    def update(self, state: torch.Tensor, reading: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """
        One step of the running average: elementwise per group.

        :param state: The ``(num_groups, 2)`` state before this step.
        :param reading: The ``(num_groups,)`` readings, ``(y - standard_mean) / offset``.
        :param weight: The ``(num_groups,)`` posterior probability that each observation came from this component (zero
         where the measure wasn't observed).
        :return: The new state (a new tensor: the old one isn't modified, since it may be kept as an earlier step's).
        """
        if self.average == 'multiplier':
            reading = self._link(reading)
        total_weight = state[:, _WEIGHT] + weight
        alpha = 1. / (total_weight + self.prior_obs)
        if self.min_alpha is not None:
            alpha = alpha.clamp_min(self.min_alpha)
        # an observation with weight w moves the average w-as-much (as with `EWMAdaptiveScaler`'s weights):
        alpha = alpha * weight
        running = state[:, _RUNNING] + alpha * (reading - state[:, _RUNNING])
        return torch.stack([running, total_weight], -1)

    def _link(self, x: torch.Tensor) -> torch.Tensor:
        # Scaling by the room above the floor keeps the link's value at 1 (a group with no history) at ~1, and makes it
        # exactly the floor-less link when the floor is 0. Instances pickled before the floor existed keep having none.
        floor = getattr(self, 'min_multiplier', 0.)
        room = 1. - floor
        return floor + room * softplus((x - floor) / room, beta=self.link_sharpness)

    def extra_repr(self) -> str:
        min_alpha = '' if self.min_alpha is None else f', min_alpha={self.min_alpha}'
        return (f"average={self.average!r}, min_multiplier={getattr(self, 'min_multiplier', 0.)}, "
                f"link_sharpness={self.link_sharpness}{min_alpha}")
