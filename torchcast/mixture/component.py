from typing import Optional, Sequence, Union

import torch

from torchcast.internals.utils import validate_scalar
from torchcast.mixture.adaptive_offset import AdaptiveOffset

#: The ``id`` of a measure's standard regime (reserved: components can't use it). E.g. a key for a per-regime
#: ``bias_adjust`` (see :class:`.Transform`).
STANDARD_REGIME_ID = '__standard__'


class StandardRegime(torch.nn.Module):
    """
    A measure's standard regime -- the usual measurement model, from which a :class:`MixtureComponent` is an offset.
    Has the same interface as a component, so the regimes of a measure (e.g. in ``MixtureModel.core_combos``) can be
    handled alike: zero offset, zero extra variance, and the fixed logit (0) that the components' logits are relative
    to.
    (Created by the :class:`.MixtureModel`. Has no parameters: its values are buffers, so they follow ``.to()``.)
    """
    is_standard = True
    id = STANDARD_REGIME_ID
    predictors = ()
    adaptive_offset = None

    def __init__(self, measure: str):
        super().__init__()
        self.measure = measure
        self.register_buffer('offset', torch.zeros(()), persistent=False)
        self.register_buffer('logit', torch.zeros(()), persistent=False)
        self.register_buffer('extra_var', torch.zeros(()), persistent=False)

    @property
    def qualified_id(self) -> str:
        """``'{measure}.__standard__'``."""
        return f'{self.measure}.{self.id}'

    def get_logit(self, X: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        :param X: Ignored (the standard regime has no predictors).
        :return: The fixed logit, 0, that the components' logits are relative to.
        """
        return self.logit

    def __repr__(self) -> str:
        return f'{type(self).__name__}(measure={repr(self.measure)})'


class MixtureComponent(torch.nn.Module):
    """
    An alternative ('weird') regime for a single measure: a learned offset from the usual state-mean, and a learned
    increase in measurement noise.

    :param measure: The measure this component applies to.
    :param offset_init: Initial value for the component's offset, relative to the standard regime's measured-mean. For
     example, if you know you're tracking anomalously low values, you can pick a value several standard-deviations
     below the global average).
    :param prob_init: Initial value for the component's base-rate, i.e. the long-run probability that an observation
     for ``measure`` comes from this component (exact when it's the only component for this measure). With
     ``predictors``, this is the base-rate when the predictors are zero.
    :param id: A unique identifier (within the measure). ``'__standard__'`` is reserved for the standard regime.
    :param predictors: Optional names of predictors of the component's base-rate: each has a learned coefficient,
     added to the component's logit (vs. the standard regime). E.g. a treatment that makes this regime more common.
     The predictors are passed to the model's ``forward()`` as a ``(num_groups, num_timesteps, len(predictors))``
     tensor ``X`` (see ``model_mat_kwarg_name``) -- or, to use a different tensor than other consumers of ``X`` (e.g.
     a ``LinearModel``), as ``{id}__X``. Like the predictors of a ``LinearModel``, they need to cover the forecast
     horizon too: the combo-prior for each timestep uses that timestep's predictors.
    :param model_mat_kwarg_name: The name of the ``forward()`` keyword-argument with the predictors (as for
     ``LinearModel``). Default 'X'.
    :param offset_predictors: Optional names of predictors of the size of the component's offset. Use them when how
     far this regime sits from the standard one depends on something you observe, e.g. a treatment that makes low
     observations less low. Each has a learned coefficient, and the offset is ``offset * exp(X @ coefs)``: the
     predictors stretch or shrink the gap to the standard regime, and never flip its sign. Without them, the only
     way a predictor can move this regime's observations is through the standard regime's mean, which moves both
     regimes alike. The predictors are passed to ``forward()`` as a ``(num_groups, num_timesteps,
     len(offset_predictors))`` tensor, ``offset_X`` or ``{id}__offset_X`` (see ``offset_model_mat_kwarg_name``), and
     need to cover the forecast horizon.
    :param offset_model_mat_kwarg_name: The name of the ``forward()`` keyword-argument with the offset's predictors.
     Default 'offset_X'.
    :param adaptive_offset: Experimental. Lets each group carry its own offset, a positive multiple of ``offset``
     learned from that group's history as the filter runs: an :class:`.AdaptiveOffset`, or True for its defaults.
     Default False: one offset for every group. With ``offset_predictors`` too, the group's multiple is learned from
     its history after dividing out what the predictors explain.
    :param update_weight: How much an observation read as this regime updates the state, from 0 to 1. Default 1, a
     full kalman update, as for the standard regime. Below 1, this regime's observations still count fully in the
     likelihood and in the posterior over regimes, but move the state less: the weight scales the measure's kalman
     gain (exactly, when it's the only measure observed). 0 means an observation read as this regime says nothing
     about the state. Why: when a component's offset is relative to the state, an observation in this regime is
     also evidence about the state, and the standard and component readings can pull the state in opposite
     directions. With a large offset, a state that's far too high can then explain an observation as this regime,
     which holds the state up, while the standard reading's pull down loses weight; the filter can settle in that
     state and stay there. A weight of 0 removes this regime's pull, so the state follows the standard readings.
    """

    is_standard = False

    def __init__(self,
                 measure: str,
                 offset_init: float,
                 prob_init: float,
                 id: str,
                 predictors: Optional[Sequence[str]] = None,
                 model_mat_kwarg_name: str = 'X',
                 adaptive_offset: Union[bool, AdaptiveOffset] = False,
                 update_weight: float = 1.0,
                 offset_predictors: Optional[Sequence[str]] = None,
                 offset_model_mat_kwarg_name: str = 'offset_X'):
        super().__init__()
        if id == STANDARD_REGIME_ID:
            raise ValueError(f"'{STANDARD_REGIME_ID}' is reserved for the standard regime; pick another `id`.")
        self.measure = measure
        self.id = id
        self.model_mat_kwarg_name = model_mat_kwarg_name
        if isinstance(predictors, str):
            raise ValueError("`predictors` should be a list of strings, not a string.")
        self.predictors = list(predictors or [])

        offset_init = validate_scalar(offset_init, 'offset_init')
        self.offset = torch.nn.Parameter(offset_init)
        self._log_extra_std = torch.nn.Parameter(torch.zeros_like(offset_init))

        prob_init = validate_scalar(prob_init, 'prob_init')
        if not 0 < prob_init < 1:
            raise ValueError(f"`prob_init` should be between 0 and 1, got {prob_init.item()}.")
        # logit relative to the standard regime, whose logit is fixed at 0
        self.logit = torch.nn.Parameter(torch.log(prob_init) - torch.log1p(-prob_init))
        self.coefs = None
        if self.predictors:
            self.coefs = torch.nn.Parameter(torch.zeros(len(self.predictors)))

        if isinstance(offset_predictors, str):
            raise ValueError("`offset_predictors` should be a list of strings, not a string.")
        self.offset_predictors = list(offset_predictors or [])
        self.offset_model_mat_kwarg_name = offset_model_mat_kwarg_name
        self.offset_coefs = None
        if self.offset_predictors:
            self.offset_coefs = torch.nn.Parameter(torch.zeros(len(self.offset_predictors)))

        if adaptive_offset is True:
            adaptive_offset = AdaptiveOffset()
        self.adaptive_offset: Optional[AdaptiveOffset] = adaptive_offset or None

        update_weight = float(update_weight)
        if not 0 <= update_weight <= 1:
            raise ValueError(f"`update_weight` should be between 0 and 1, got {update_weight}.")
        self.update_weight = update_weight

    @property
    def qualified_id(self) -> str:
        """``'{measure}.{id}'``: unique across all of a model's components (``id`` is unique within a measure)."""
        return f'{self.measure}.{self.id}'

    def get_logit(self, X: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        :param X: If the component has predictors, a ``(..., len(predictors))`` tensor.
        :return: The logit vs. the standard regime: a scalar, or ``X.shape[:-1]`` with predictors.
        """
        if not self.predictors:
            return self.logit
        if X is None:
            raise ValueError(f"MixtureComponent '{self.id}' has predictors, so needs `X` for its base-rate.")
        return self.logit + X @ self.coefs

    def get_log_offset_multiplier(self, X: torch.Tensor) -> torch.Tensor:
        """
        :param X: A ``(..., len(offset_predictors))`` tensor.
        :return: The log of what the ``offset_predictors`` multiply the offset by, with shape ``X.shape[:-1]``.
        """
        return X @ self.offset_coefs

    @property
    def extra_var(self) -> torch.Tensor:
        """The variance this regime adds to the measurement-noise variance."""
        return self._log_extra_std.exp() ** 2

    def __repr__(self) -> str:
        return f'{type(self).__name__}(id={repr(self.id)}, measure={repr(self.measure)})'
