from warnings import warn

import torch

from typing import Sequence, Optional, Union, Collection

from torch.nn.functional import softplus

from torchcast.process import Process
from torchcast.process.utils import ProcessKwarg, StateElement, standardize_decay


class LinearModel(Process):
    """
    Adds the effects of external predictors, as a regression whose coefficients are part of the state.

    :param id: A unique identifier for the process.
    :param predictors: The names of the predictors. You pass their values to the model's ``forward()`` as a
     ``(num_groups, num_timesteps, len(predictors))`` tensor (see ``model_mat_kwarg_name``).
    :param measure: The name of the measure this process belongs to. Can be omitted if the model has one measure.
    :param fixed: Whether the coefficients stay fixed over time. By default they do: we're uncertain about them at
     the start of each series, and grow more confident as we see more data. With ``fixed=False``, they evolve over
     time (dynamic regression), so their uncertainty levels off at a nonzero value. You can also pass the names of
     the predictors whose coefficients are fixed. Only ``KalmanFilter`` supports evolving coefficients, not
     ``ExpSmoother``.
    :param decay: Makes the coefficients decay towards zero as the forecast horizon increases. ``True`` learns the
     decay between .98 and 1; pass a tuple to set the bounds yourself. Default None (no decay).
    :param model_mat_kwarg_name: The name of the ``forward()`` keyword-argument with the predictors. Default 'X'. If
     several processes use the same name, you can give one of them its own tensor, as
     ``{id}__{model_mat_kwarg_name}``.
    """

    def __init__(self,
                 id: str,
                 predictors: Sequence[str],
                 measure: Optional[str] = None,
                 fixed: Union[bool, Collection[str]] = True,
                 decay: Optional[tuple[float, float]] = None,
                 model_mat_kwarg_name: str = 'X'):

        if isinstance(fixed, str):
            raise ValueError(f"`fixed` should be a collection of strings not a single string.")
        elif hasattr(fixed, '__contains__'):
            unexpected = set(fixed) - set(predictors)
            if unexpected:
                raise ValueError(f"fixed={fixed} contains elements not in predictors={predictors}: {unexpected}")
        else:
            fixed = list(predictors) if fixed else []

        self.predictors = predictors

        super().__init__(
            id=id,
            state_elements=self._init_state_elements(predictors, fixed),
            measure=measure
        )
        self.model_mat_kwarg_name = model_mat_kwarg_name

        for se in self.state_elements.values():
            se_decay = standardize_decay(decay, lower=.98)
            _has_decay = not isinstance(se_decay, float) or se_decay < 1.0
            if _has_decay and se.name in fixed:
                warn(f"[{self.id}.{se.name}]: decay=True, fixed=True not recommended.")
            se.set_transition_to(se, multi=se_decay)

    @property
    def measurement_kwargs(self) -> Sequence[ProcessKwarg]:
        return [ProcessKwarg(name=self.model_mat_kwarg_name, is_group_time_tensor=True)]

    def _init_state_elements(self, predictors: Sequence[str], fixed: Sequence[str]) -> Sequence[StateElement]:
        if isinstance(predictors, str):
            raise ValueError(f"`predictors` should be a sequence of strings, not a single string: {predictors}")
        return [
            StateElement(name=p, measure_multi=None, has_process_variance=p not in fixed)
            for p in predictors
        ]

    def get_measurement_matrix(self, **kwargs) -> torch.Tensor:
        X = kwargs.pop(self.model_mat_kwarg_name, None)
        if X is None:
            raise TypeError(f"{self.id}.get_measurement_matrix() missing `{self.model_mat_kwarg_name}` argument")
        if kwargs:
            raise ValueError(f"{self.id}.get_measurement_matrix() received unexpected kwargs: {set(kwargs)}")
        assert not torch.isnan(X).any()
        assert not torch.isinf(X).any()
        if X.shape[-1] != self.rank:
            raise ValueError(
                f"process '{self.id}' received X that has shape {X.shape}, but expected last dim to "
                f"match len(predictors) {self.rank}."
            )
        return X


class SaturatedLinearModel(LinearModel):
    """
    Like :class:`.LinearModel`, but the predictors' effect saturates as it approaches a learned ceiling. It's
    nonlinear, so the model uses the extended kalman filter.

    With ``yhat = X @ coefficients``, a plain linear model has ``measured_mean = yhat``. Here, ``measured_mean`` is
    about ``yhat`` far below the ceiling, and about the ceiling when ``yhat`` is near or above it. The
    measurement-function is:

    .. code-block:: text

        measured_mean = yhat - (1. / s) * softplus(s * (yhat - ceiling))

    ``s`` is a sharpness parameter, scaled to the inverse of the ceiling's height, so the curve gets sharper as the
    ceiling lowers. This keeps the relationship between ``yhat`` and ``measured_mean`` the same far below the ceiling,
    i.e. the ceiling doesn't move where ``yhat`` crosses the origin.

    :param id: A unique identifier for the process.
    :param predictors: The names of the predictors.
    :param measure: The name of the measure this process belongs to. Can be omitted if the model has one measure.
    :param fixed: Whether the coefficients stay fixed over time. See :class:`.LinearModel`.
    :param fix_ceiling: Like ``fixed``, but for the ceiling.
    :param decay: See :class:`.LinearModel`.
    :param model_mat_kwarg_name: See :class:`.LinearModel`.
    :param ceiling_init_value: The initial value for the ceiling's prior. Defaults to 1, plus some jitter. If your
     measure isn't centered or scaled, an informed guess here can speed up optimization.
    :param anchor: The value of ``yhat`` at which ``measured_mean`` converges to ``yhat``, as ``yhat`` falls from
     the ceiling. You usually want to leave this at zero, but that assumes your predictors are centered.
    """
    linear_measurement = False
    base_sharpness = 6.0

    def __init__(self,
                 id: str,
                 predictors: Sequence[str],
                 measure: Optional[str] = None,
                 fixed: Union[bool, Collection[str]] = True,
                 fix_ceiling: bool = True,
                 decay: Optional[tuple[float, float]] = None,
                 model_mat_kwarg_name: str = 'X',
                 ceiling_init_value: Optional[float] = None,
                 anchor: float = 0.0):
        self.fix_ceiling = fix_ceiling
        super().__init__(
            id=id,
            predictors=predictors,
            measure=measure,
            fixed=fixed,
            decay=decay,
            model_mat_kwarg_name=model_mat_kwarg_name
        )

        # ceiling initial value:
        if ceiling_init_value is None:
            ceiling_init_value = 1.0 + torch.randn(1).item() / 10
        with torch.no_grad():
            assert list(self.state_elements)[-1] == '_ceiling'
            self.initial_mean[-1] = ceiling_init_value

        # yhat value below which y~=yhat (regardless of ceiling value)
        self.anchor = anchor

    def _init_state_elements(self,
                             predictors: Sequence[str],
                             fixed: Sequence[str]) -> Sequence[StateElement]:
        assert '_ceiling' not in predictors, f"`_ceiling` is a reserved name for {type(self).__name__}"
        coefs = [
            StateElement(name=p, measure_multi=None, has_process_variance=p not in fixed)
            for p in predictors
        ]
        return coefs + [StateElement(name='_ceiling', measure_multi=None, has_process_variance=not self.fix_ceiling)]

    def get_measurement_matrix(self, X: torch.Tensor) -> torch.Tensor:
        raise TypeError(f"This method should never be called because {self.id} has nonlinear measure-fun.")

    @property
    def num_predictors(self) -> int:
        return len(self.predictors)

    def prepare_measurement_cache(self, **kwargs) -> dict:
        X = kwargs.pop(self.model_mat_kwarg_name, None)
        if X is None:
            raise TypeError(f"{self.id}.prepare_measurement_cache() missing `{self.model_mat_kwarg_name}` argument")
        if kwargs:
            raise ValueError(f"{self.id}.prepare_measurement_cache() received unexpected kwargs: {set(kwargs)}")
        assert not torch.isnan(X).any()
        assert not torch.isinf(X).any()
        if X.shape[-1] != self.num_predictors:
            raise ValueError(
                f"process '{self.id}' received X that has shape {X.shape}, but expected last dim to "
                f"match len(predictors) {self.num_predictors}."
            )
        return {
            'X': X.unbind(1),
            's': [None] * X.shape[1],
            'yhat': [None] * X.shape[1]
        }

    def get_measured_mean(self, mean: torch.Tensor, time: int, cache: dict) -> torch.Tensor:
        X = cache['X'][time]
        coefs = mean[:, :self.num_predictors]
        ceiling = mean[:, self.num_predictors]
        yhat = cache['yhat'][time] = (X * coefs).sum(-1)
        return _sat_measured_mean(
            yhat,
            ceiling=ceiling,
            sharpness=self.base_sharpness,
            anchor=self.anchor,
        )

    def get_measurement_jacobian(self, mean: torch.Tensor, time: int, cache: dict) -> torch.Tensor:
        return _sat_jacobian(
            X=cache['X'][time],
            yhat=cache['yhat'][time],
            ceiling=mean[:, self.num_predictors],
            sharpness=self.base_sharpness,
            anchor=self.anchor,
        )


def _sat_measured_mean(yhat: torch.Tensor,
                       ceiling: torch.Tensor,
                       sharpness: float,
                       anchor: float) -> torch.Tensor:
    d = (ceiling - anchor).clamp(min=1e-6)
    s = sharpness / d
    nl_mask = yhat > ceiling / sharpness
    adjustment = torch.zeros_like(yhat)
    adjustment[nl_mask] = softplus(s[nl_mask] * (yhat[nl_mask] - ceiling[nl_mask])) / s[nl_mask]
    # quick note on `nl_mask`:
    # the idea with this saturation approach is that when yhat << ceiling, the problem should reduce to linear
    # (`adjustment` asymptotes to 0), and when yhat >> ceiling, then the output is just the ceiling (i.e. the
    # ``adjustment = yhat + ceiling``, so ``yhat - adjustment`` just equals ceiling).
    # the problem is that the adjustment doesn't quite asymptote towards zero when yhat << ceiling. specifically if
    # yhat is reasonable but ceiling is growing, the adjustment instead asymptotes towards
    # ``(ceiling / sharpness) * exp(-sharpness)``. this means, counter-intuitively, that in this regime, larger ceiling
    # values actually push *down* our output relative to yhat (instead of bringing it upwards). this is as confusing
    # for us as it is for the optimizer.
    # to help with this, we want to ignore the adjustment around where this counter-intuitive behavior starts. where is
    # that? for a pair of ceilings, it starts at the yhat where their two ``adjustment`` curves cross, (i.e. where
    # ceil_larger switches from having higher outputs to having lower outputs than ceil_smaller's outputs). This is
    # ``ceil_larger*ceil_smaller * log(ceil_smaller/ceil_larger) / (sharpness * (ceil_smaller - ceil_larger))``. If we
    # then use taylor expansions to understand the limiting behavior as the two ceilings get closer together, we
    # get a fairly principled cutoff for when we should start ignoring the adjustment, which is how ``nl_mask`` is
    # defined above.
    return yhat - adjustment


def _sat_jacobian(X: torch.Tensor,
                  yhat: torch.Tensor,
                  ceiling: torch.Tensor,
                  sharpness: float,
                  anchor: float) -> torch.Tensor:
    d = ceiling - anchor
    ac_mask = d > 1e-6  # mask indicating ceiling is above anchor (below that `s` doesnt work)
    d = d.clamp(min=1e-6)
    s = sharpness / d

    u = yhat - ceiling
    su = (s * u).clamp(min=-20, max=20)
    sigma = torch.sigmoid(su)

    nl_mask = yhat > ceiling / sharpness  # mask indicating we're in nonlinear regime (see _sat_measured_mean)

    # ceil derivs:
    _mask = nl_mask & ac_mask
    path2 = torch.zeros_like(sigma)
    path2[_mask] = -softplus(su[_mask]) / (s[_mask] * d[_mask]) + (u[_mask] / d[_mask]) * sigma[_mask]
    ceil_derivs = torch.zeros_like(sigma)
    ceil_derivs[nl_mask] = (sigma[nl_mask] + path2[nl_mask].clamp(min=-1., max=1.)).clamp(min=0.)

    # coef derivs:
    coef_deriv_multi = torch.ones_like(sigma)
    coef_deriv_multi[nl_mask] = (1. - sigma[nl_mask])
    coef_derivs = X * coef_deriv_multi.unsqueeze(-1)

    return torch.cat([coef_derivs, ceil_derivs.unsqueeze(-1)], dim=-1)
