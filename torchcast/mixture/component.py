from typing import Optional, Sequence

import torch

from torchcast.internals.utils import validate_scalar

#: The ``id`` of a measure's standard regime (reserved: components can't use it). E.g. a key for a per-regime
#: ``bias_adjust`` (see :class:`.Transform`).
STANDARD_REGIME_ID = '__standard__'


class StandardRegime(torch.nn.Module):
    """
    Represents a measure's usual measurement model, the regime that each :class:`MixtureComponent` is an offset from.

    It has the same interface as a component, so code can loop over a measure's regimes (e.g. in
    ``MixtureModel.core_combos``) without special-casing it. Its offset and extra variance are zero, and its logit is
    fixed at 0; the components' logits are relative to it. The :class:`.MixtureModel` creates these. They have no
    parameters, and their values are buffers so that they follow ``.to()``.
    """
    is_standard = True
    id = STANDARD_REGIME_ID
    predictors = ()

    def __init__(self, measure: str):
        super().__init__()
        self.measure = measure
        self.register_buffer('offset', torch.zeros(()), persistent=False)
        self.register_buffer('logit', torch.zeros(()), persistent=False)
        self.register_buffer('extra_var', torch.zeros(()), persistent=False)

    @property
    def qualified_id(self) -> str:
        """The regime's name across all measures, ``'{measure}.__standard__'``."""
        return f'{self.measure}.{self.id}'

    def get_logit(self, X: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Returns the fixed logit, 0, that the components' logits are relative to.

        :param X: Ignored, since the standard regime has no predictors.
        """
        return self.logit

    def __repr__(self) -> str:
        return f'{type(self).__name__}(measure={repr(self.measure)})'


class MixtureComponent(torch.nn.Module):
    """
    Adds an alternative regime to a measure, for observations that the usual model explains badly (e.g. occasional
    low outliers).

    In this regime, an observation is the usual measured-mean plus a learned offset, and its measurement-noise
    variance has a learned amount added. Pass components to a model with its ``mixture`` argument.

    :param measure: The measure this component applies to.
    :param offset_init: The initial offset from the standard regime's measured-mean. For example, if you're tracking
     anomalously low values, you might start it several standard-deviations below the typical value.
    :param prob_init: The initial base-rate, which is the long-run probability that an observation of ``measure``
     comes from this component. It's exact when this is the measure's only component. With ``predictors``, it's the
     base-rate when the predictors are zero.
    :param id: A name for the component, unique within its measure. ``'__standard__'`` is reserved for the standard
     regime.
    :param predictors: Optional names of predictors of the base-rate, e.g. a treatment that makes this regime more
     common. Each gets a learned coefficient, added to the component's logit. You pass them to the model's
     ``forward()`` as a ``(num_groups, num_timesteps, len(predictors))`` tensor ``X``. If other consumers of ``X``
     (e.g. a ``LinearModel``) need a different tensor, pass this one as ``{id}__X`` instead. Like a
     ``LinearModel``'s predictors, they need to cover the forecast horizon, since each timestep's regime
     probabilities use that timestep's predictors.
    :param model_mat_kwarg_name: The name of the ``forward()`` keyword-argument with the predictors, as for
     ``LinearModel``. Default 'X'.
    """

    is_standard = False

    def __init__(self,
                 measure: str,
                 offset_init: float,
                 prob_init: float,
                 id: str,
                 predictors: Optional[Sequence[str]] = None,
                 model_mat_kwarg_name: str = 'X'):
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

    @property
    def qualified_id(self) -> str:
        """The component's name across all measures, ``'{measure}.{id}'``. (``id`` is only unique within a measure.)"""
        return f'{self.measure}.{self.id}'

    def get_logit(self, X: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Returns the component's logit relative to the standard regime. Without predictors it's a scalar; with them
        it has shape ``X.shape[:-1]``.

        :param X: If the component has predictors, a ``(..., len(predictors))`` tensor of them.
        """
        if not self.predictors:
            return self.logit
        if X is None:
            raise ValueError(f"MixtureComponent '{self.id}' has predictors, so needs `X` for its base-rate.")
        return self.logit + X @ self.coefs

    @property
    def extra_var(self) -> torch.Tensor:
        """The variance this regime adds to the measurement-noise variance."""
        return self._log_extra_std.exp() ** 2

    def __repr__(self) -> str:
        return f'{type(self).__name__}(id={repr(self.id)}, measure={repr(self.measure)})'
