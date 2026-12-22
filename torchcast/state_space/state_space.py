from typing import List, Optional, Sequence, Union, TYPE_CHECKING, Callable
from warnings import warn

import numpy as np
import torch

from tqdm.auto import tqdm

from torchcast.internals.batch_design import TransitionModel, MeasurementModel, MeasureFun
from torchcast.internals.hessian import hessian
from torchcast.internals.monte_carlo import FixedWhiteNoise
from torchcast.internals.utils import repeat, true1d_idx, get_nan_groups
from torchcast.covariance import Covariance
from torchcast.process.regression import Process
from torchcast.mixture import MixtureModel, MixtureComponent

from .state import StateTuple, _as_state_tuple
from .predictions import Predictions
from .adaptive_scaling import EWMAdaptiveScaler, AdaptiveScaler

if TYPE_CHECKING:
    from torchcast.utils.stopping import Stopping


class StateSpaceModel(torch.nn.Module):
    """
    Base-class for any :class:`torch.nn.Module` which generates predictions/forecasts using a state-space model.

    :param processes: A list of :class:`.Process` modules.
    :param measures: A list of strings specifying the names of the dimensions of the time-series being measured.
    :param measure_covariance: A module created with ``Covariance.from_measures(measures)``.
    :param measure_funs: A dictionary mapping measure-names to measurement-functions. Currently only supports 'sigmoid'.
    :param adaptive_scaling: Experimental feature to adaptively scale the covariance as a function of residuals. This
     is useful if different groups have very different magnitudes.
    :param mixture: Experimental. A :class:`.MixtureModel` of alternative regimes for one or more measures -- e.g. for
     outliers, which are then explained by a mixture component rather than updating the state. Can also pass a list of
     :class:`.MixtureComponent` objects, as shorthand for ``MixtureModel(components)``.
    """

    def __init__(self,
                 processes: Sequence['Process'],
                 measures: Sequence[str],
                 measure_covariance: Optional[Covariance] = None,
                 measure_funs: Optional[dict[str, str]] = None,
                 adaptive_scaling: Union[bool, AdaptiveScaler] = False,
                 mixture: Union[MixtureModel, Sequence[MixtureComponent], None] = None):
        super().__init__()

        # measures:
        assert isinstance(measures, (tuple, list)), "`measures` must be a list/tuple"
        self.measures = measures

        if measure_covariance is None:
            measure_covariance = Covariance.from_measures(measures)
        else:
            assert measure_covariance.rank == 1 or measure_covariance.rank == len(measures)
        self.measure_covariance = measure_covariance.set_id('measure_covariance')

        self.measure_funs = {}
        for m, alias in (measure_funs or {}).items():
            self.measure_funs[m] = MeasureFun.from_alias(alias)

        if not self.measure_covariance.param_rank and adaptive_scaling:
            warn("Adaptive scaling cannot be applied since there's no measure variance.")
            adaptive_scaling = False
        if adaptive_scaling is True:
            adaptive_scaling = EWMAdaptiveScaler(num_measures=self.measure_covariance.param_rank)
        self.adaptive_scaling = adaptive_scaling

        self._mc_sampling = None

        # processes:
        self.dt_unit = None
        self.processes = torch.nn.ModuleDict()
        for process in processes:
            if process.id in self.processes:
                raise ValueError(f"duplicate process id: {process.id}")
            self.processes[process.id] = process

            if process.has_measure:
                if process.measure not in measures:
                    raise ValueError(f"'{process.id}' has measure '{process.measure}' not in `measures`.")
            else:
                if len(measures) > 1:
                    raise ValueError(f"Must set measure for '{process.id}' since there are multiple measures.")
                process.measure = measures[0]

            if process.dt_unit:
                if self.dt_unit and self.dt_unit != process.dt_unit:
                    raise ValueError(
                        f"found multiple dt-units across processes: {self.dt_unit} and {process.dt_unit}"
                    )
                else:
                    self.dt_unit = process.dt_unit

        if mixture is not None and not isinstance(mixture, MixtureModel):
            mixture = MixtureModel(mixture)
        self.mixture: Optional[MixtureModel] = mixture
        if self.mixture is not None:
            self.mixture.validate(measures, non_gaussian_measures=self._non_gaussian_measures)

    def __setstate__(self, state: dict):
        # models pickled before mixture components existed have no ``mixture`` attribute:
        if 'mixture' not in state and 'mixture' not in state.get('_modules', {}):
            state['mixture'] = None
        super().__setstate__(state)

    @property
    def _non_gaussian_measures(self) -> Sequence[str]:
        """
        Measures whose likelihood isn't gaussian. These can't have mixture components, and are excluded when scoring
        regime-probabilities.
        """
        return ()

    def forward(self,
                y: Optional[torch.Tensor] = None,
                n_step: Union[int, float] = 1,
                start_offsets: Optional[Sequence] = None,
                out_timesteps: Optional[Union[int, float]] = None,
                initial_state: Union[tuple[torch.Tensor, torch.Tensor], torch.Tensor, None] = None,
                every_step: bool = True,
                include_updates_in_output: bool = False,
                simulate: Optional[int] = None,
                prediction_kwargs: Optional[dict] = None,
                generator: Optional[torch.Generator] = None,
                **kwargs) -> 'Predictions':
        """
        Generate n-step-ahead predictions from the model.

        :param y: A (group X time X measures) tensor. Optional if ``initial_state`` is specified.
        :param n_step: What is the horizon for the predictions output for each timepoint? Defaults to one-step-ahead
         predictions (i.e. n_step=1).
        :param start_offsets: If your model includes seasonal processes, then these needs to know the start-time for
         each group in ``y``. If you passed ``dt_unit`` when constructing those processes, then you should pass an
         array of datetimes here. Otherwise you can pass an array of integers. Or leave ``None`` if there are no
         seasonal processes.
        :param out_timesteps: The number of timesteps to produce in the output. This is useful when passing a tensor
         of predictors that goes later in time than the `input` tensor -- you can specify ``out_timesteps=X.shape[1]``
         to get forecasts into this later time horizon.
        :param initial_state: The initial prediction for the state of the system. This is a tuple of mean, cov
         tensors you might extract from a previous call to forward (see ``include_updates_in_output`` below); you would
         have a ``Predictions`` object, which you can call :func:`get_state_at_times()` on. If left unset, will learn
         the initial state from the data. You can also pass a mean but not a cov, in situations where you want to
         predict the initial state mean but use the default cov. For models with mixture components, pass the
         :class:`.StateTuple` returned by ``get_state_at_times()`` to also carry over the combo-probabilities (with a
         plain ``(mean, cov)`` tuple, the combo-probabilities start from the transition's ``initial()``).
        :param every_step: By default, ``n_step`` ahead predictions will be generated at every timestep. If
         ``every_step=False``, then these predictions will only be generated every `n_step` timesteps. For example,
         with hourly data, ``n_step=24`` and ``every_step=True``, each timepoint would be a forecast generated with
         data 24-hours in the past. But with ``every_step=False`` the first timestep would be 1-step-ahead, the 2nd
         would be 2-step-ahead, ... the 23rd would be 24-step-ahead, the 24th would be 1-step-ahead, etc. The advantage
         to ``every_step=False`` is speed: training data for long-range forecasts can be generated without requiring
         the model to produce and discard intermediate predictions every timestep.
        :param include_updates_in_output: If False, only the ``n_step`` ahead predictions are included in the output.
         This means that we cannot use this output to generate the ``initial_state`` for subsequent forward-passes. Set
         to True to allow this -- False by default to reduce memory.
        :param simulate: If specified, will generate `simulate` state-trajectories from the model (see
         :func:`simulate`): the output's states are the simulated ones (rather than predictions). Requires
         ``n_step=1``.
        :param generator: With ``simulate``, an optional :class:`torch.Generator` for the simulation's draws, for
         reproducibility.
        :param prediction_kwargs: A dictionary of kwargs to pass to initialize ``Predictions()``.
        :param kwargs: Further arguments passed to the `processes`. For example, the :class:`.LinearModel` expects an
         ``X`` argument for predictors.
        :return: A :class:`.Predictions` object with :func:`Predictions.log_prob()` and
         :func:`Predictions.to_dataframe()` methods.
        """

        init_combo_probs = getattr(initial_state, 'combo_probs', None)
        init_scaling = getattr(initial_state, 'scaling', None)
        init_offset_state = getattr(initial_state, 'offset_state', None)
        initial_state = self._prepare_initial_state(
            initial_state,
            start_offsets=start_offsets,
        )
        if simulate and simulate > 1:
            init_mean, init_cov = initial_state
            initial_state = repeat(init_mean, simulate, dim=0), repeat(init_cov, simulate, dim=0)
            if init_combo_probs is not None:
                init_combo_probs = repeat(init_combo_probs, simulate, dim=0)
            if init_scaling is not None:
                init_scaling = {k: repeat(v, simulate, dim=0) for k, v in init_scaling.items()}
            if init_offset_state is not None:
                init_offset_state = {k: repeat(v, simulate, dim=0) for k, v in init_offset_state.items()}
            if start_offsets is not None:  # need to repeat for passing to predictions.set_metadata
                start_offsets = repeat(np.asarray(start_offsets), simulate, dim=0)

            kwargs = {
                k: (repeat(v, simulate, dim=0) if isinstance(v, (torch.Tensor, np.ndarray)) else v)
                for k, v in kwargs.items()
            }
            if prediction_kwargs:  # (e.g. BinomialFilter's num_obs)
                prediction_kwargs = {
                    k: (repeat(v, simulate, dim=0) if isinstance(v, (torch.Tensor, np.ndarray)) else v)
                    for k, v in prediction_kwargs.items()
                }

        n_step = int(n_step)
        assert n_step > 0
        if simulate and n_step > 1:
            raise ValueError("`simulate` requires `n_step=1`: the output's states are the simulated ones.")

        meanu, covu, inputs, num_groups, out_timesteps = self._standardize_input(
            y,
            initial_state,
            out_timesteps=out_timesteps
        )

        # # used by fit() to reduce unneeded computations:
        last_measured_per_group = kwargs.pop('last_measured_per_group', None)
        if last_measured_per_group is None:
            last_measured_per_group = torch.full((num_groups,), out_timesteps, dtype=torch.int, device=meanu.device)
        nan_groups = kwargs.pop('nan_groups', None)
        if nan_groups is None:
            nan_groups = [None] * out_timesteps
        # # /

        # todo: update Covariance class to make this less hacky:
        mcov_kwargs = {}
        if self.measure_covariance.expected_kwargs:
            mcov_kwargs = {k: kwargs[k] for k in self.measure_covariance.expected_kwargs}
        measure_covs = list(self.measure_covariance(mcov_kwargs, num_groups, out_timesteps).unbind(1))

        # the adaptive-scaler's state, and the multiplier for the first step: continued from `initial_state` if it
        # carries them (e.g. from `get_state_at_times()`), otherwise fresh.
        init_multiplier = None
        if self.adaptive_scaling:
            self.adaptive_scaling.reset()
            if init_scaling is not None:
                init_scaling = dict(init_scaling)
                init_multiplier = init_scaling.pop('multiplier')
                self.adaptive_scaling.set_state(init_scaling)
        elif init_scaling is not None:
            raise ValueError("`initial_state` has a `scaling` state, but this model has no `adaptive_scaling`.")

        #
        predict_kwargs, update_kwargs, used_keys = self._parse_kwargs(
            num_groups=num_groups,
            num_timesteps=out_timesteps,
            measure_covs=measure_covs,
            **kwargs
        )
        used_keys.update(mcov_kwargs)

        transition_model = self._make_transition_model(num_groups=num_groups, num_timesteps=out_timesteps)
        measurement_model = self._make_measurement_model(num_groups=num_groups, num_timesteps=out_timesteps, **kwargs)
        used_keys = used_keys.union(measurement_model.used_keys)
        # (None without mixture components)
        combo_prior, base_probs, mixture_keys = self._prepare_combos(
            kwargs, init_combo_probs=init_combo_probs, num_groups=num_groups, num_timesteps=out_timesteps
        )
        used_keys.update(mixture_keys)
        offset_state = self._prepare_offset_state(init_offset_state, num_groups=num_groups, like=meanu)
        # (what mixture components' ``offset_predictors`` multiply their offsets by: known for every timestep)
        predicted_offsets = {}
        if self.mixture is not None:
            predicted_offsets, offset_keys = self.mixture.get_predicted_offsets(kwargs, num_timesteps=out_timesteps)
            used_keys.update(offset_keys)
        unused_kwargs = set(kwargs) - used_keys
        if unused_kwargs:
            raise RuntimeError(f"Unexpected kwargs in {type(self).__name__}.forward(): {set(unused_kwargs)})")

        # first loop through to do predict -> update
        scaling1step = init_multiplier
        scale1s = []
        scaling_states1 = []  # the scaler's state (incl. the multiplier) before each step's update
        scaling_statesu = []  # ... and after
        meanus = []
        covus = []
        mean1s = []
        cov1s = []
        combo1s = []
        combous = []
        offset_states1 = []  # the adaptive offsets' state before each step's update
        offset_statesu = []  # ... and after
        for t in range(out_timesteps):
            tmask = (t <= last_measured_per_group)
            mean1step, transition_mat = transition_model(meanu, time=t, mask=tmask)
            cov1step = self._predict_cov(
                cov=covu,
                transition_mat=transition_mat,
                **{k: v[t] for k, v in predict_kwargs.items()},
                scaling=scaling1step,
                mask=tmask
            )
            mean1s.append(mean1step)
            cov1s.append(cov1step)
            scale1s.append(scaling1step)
            scaling_states1.append(self._get_scaling_state(scaling1step, num_groups, like=mean1step))
            combo1s.append(combo_prior)
            if predicted_offsets:
                offset_state = {**offset_state, **{k: v[:, t] for k, v in predicted_offsets.items()}}
            offset_states1.append(offset_state)

            combo_post = combo_prior  # unless updated below
            if simulate:
                z = torch.randn(mean1step.shape, generator=generator, dtype=mean1step.dtype, device=mean1step.device)
                meanu = mean1step + (torch.linalg.cholesky(cov1step) @ z.unsqueeze(-1)).squeeze(-1)
                covu = torch.eye(meanu.shape[-1], dtype=meanu.dtype, device=meanu.device) * 1e-6
                covu = covu.expand(num_groups, -1, -1)
                # the observations at t are generated from the simulated state (not from a fresh draw of the
                # prior, which would ignore the process-noise that the trajectory carries forward), so it's the
                # output's state for t:
                mean1s[-1], cov1s[-1] = meanu, covu
                if combo_prior is not None:
                    # likewise the regime: drawn from the prior, then rolled forward (so e.g. a sticky regime
                    # persists, as in the model)
                    combo = torch.multinomial(combo_prior, 1, generator=generator).squeeze(-1)
                    combo_post = torch.nn.functional.one_hot(combo, combo_prior.shape[-1]).to(combo_prior.dtype)
                    combo1s[-1] = combo_post
            elif t < len(inputs):
                measured_mean, measure_mat = measurement_model(mean1step, time=t)
                measure_cov = self._apply_cov_scaling(measure_covs[t], scaling1step)
                offset_multipliers = None
                if offset_state is not None:
                    offset_multipliers = self.mixture.get_offset_multipliers(offset_state)
                state = self._update_step_with_nans(
                    input=inputs[t],
                    mean=mean1step,
                    cov=cov1step,
                    measured_mean=measured_mean,
                    measure_mat=measure_mat,
                    measure_cov=measure_cov,
                    nan_groups=nan_groups[t],
                    combo_prior=combo_prior,
                    offset_multipliers=offset_multipliers,
                    **{k: v[t] for k, v in update_kwargs.items()}
                )
                meanu, covu = state
                combo_post = state.combo_probs
                if offset_state is not None:
                    offset_state = self.mixture.update_offset_state(
                        offset_state,
                        input=inputs[t],
                        measured_mean=measured_mean,
                        combo_post=combo_post,
                        measures=self.measures
                    )
                scaling1step = self._get_scaling_multi(measured_mean, inputs[t], combo_probs=combo_post)
            else:
                meanu, covu = mean1step, cov1step

            meanus.append(meanu)
            covus.append(covu)
            combous.append(combo_post)
            offset_statesu.append(offset_state)
            scaling_statesu.append(self._get_scaling_state(scaling1step, num_groups, like=mean1step))
            if self.mixture is not None and t + 1 < out_timesteps:
                combo_prior = self.mixture.get_next_prior(combo_post, base_probs[t + 1])

        # 2nd loop to get n_step predicts:
        meanps = {}
        covps = {}
        combops = {}
        scalingps = {}  # (the state of the update each prediction was rolled forward from)
        offsetps = {}  # (likewise: the adaptive offsets don't change without observations)
        for t1 in range(out_timesteps):
            # tu: time of update
            # t1: time of 1step
            tu = t1 - 1

            # - if every_step, we run this loop every iter
            # - if not every_step, we run this loop every nth iter
            if every_step or (t1 % n_step) == 0:
                # already had to generate h=1 above:
                meanp, covp, scaling, combop = mean1s[t1], cov1s[t1], scale1s[t1], combo1s[t1]
                for h in range(1, n_step + 1):
                    tu_h = tu + h
                    if tu_h >= out_timesteps:
                        break
                    if h > 1:
                        tmask = (tu_h <= last_measured_per_group)
                        meanp, F = transition_model(meanp, time=tu_h, mask=tmask)
                        covp = self._predict_cov(
                            cov=covp,
                            transition_mat=F,
                            **{k: v[tu_h] for k, v in predict_kwargs.items()},
                            scaling=scaling,
                            mask=tmask
                        )
                        if combop is not None:
                            combop = self.mixture.get_next_prior(combop, base_probs[tu_h])
                    if tu_h not in meanps:
                        meanps[tu_h] = meanp
                        covps[tu_h] = covp
                        combops[tu_h] = combop
                        scalingps[tu_h] = scaling_states1[t1]
                        offsetps[tu_h] = offset_states1[t1]
                        if predicted_offsets:  # (the adaptive part is as of ``t1``; the predicted part is ``tu_h``'s)
                            offsetps[tu_h] = {**offsetps[tu_h], **{k: v[:, tu_h] for k, v in predicted_offsets.items()}}
                        measure_covs[tu_h] = self._apply_cov_scaling(measure_covs[tu_h], scaling)
                    else:
                        # n_step>1 generally should only assign to meanps when tu_h = tu + n_step;
                        # but the exception is the first n_step timesteps where we do not have the 'forecast-from'
                        # timepoint in the input
                        assert every_step

        preds = [
            StateTuple(meanps[t], covps[t], combo_probs=combops[t], scaling=scalingps[t], offset_state=offsetps[t])
            for t in range(out_timesteps)
        ]

        if include_updates_in_output:
            updates = [
                StateTuple(m, c, combo_probs=r, scaling=s, offset_state=o)
                for m, c, r, s, o in zip(meanus, covus, combous, scaling_statesu, offset_statesu)
            ]
        else:
            updates = None

        prediction_kwargs = prediction_kwargs or {}
        preds = self._generate_predictions(
            preds=preds,
            updates=updates,
            measure_covs=measure_covs,
            measurement_model=measurement_model,
            **prediction_kwargs
        )
        return preds.set_metadata(
            start_offsets=start_offsets if start_offsets is not None else np.zeros(num_groups, dtype='int'),
            dt_unit=self.dt_unit
        )

    def _make_transition_model(self, num_groups: int, num_timesteps: int) -> TransitionModel:
        """
        The transition model for a forward pass. By default it's block-diagonal by process (each process's states
        transition only among themselves); subclasses can override this, e.g. to add transitions from one process's
        states to another's.
        """
        return TransitionModel(
            processes=self.processes,
            measures=self.measures,
            num_groups=num_groups,
            num_timesteps=num_timesteps,
        )

    def _make_measurement_model(self, num_groups: int, num_timesteps: int, **kwargs) -> MeasurementModel:
        """
        The measurement model for a forward pass: each process's states measured by its own measure. Subclasses can
        override this, e.g. to have a measure load on another measure's states.

        :param kwargs: ``forward()``'s keyword-arguments (e.g. the processes' predictors).
        """
        return MeasurementModel(
            processes=self.processes,
            measures=self.measures,
            num_groups=num_groups,
            num_timesteps=num_timesteps,
            measure_funs=self.measure_funs,
            **kwargs
        )

    def _apply_cov_scaling(self,
                           cov: torch.Tensor,
                           scaling: Optional[torch.Tensor],
                           is_process_cov: bool = False) -> torch.Tensor:

        if scaling is None:
            return cov
        assert scaling.shape[-1] == len(self.measures)

        if is_process_cov:
            assert cov.shape[-1] == self.state_rank
            if len(scaling.shape) == 1:
                scaling = scaling.unsqueeze(0)
            elif len(scaling.shape) != 2:
                raise ValueError(f"Expected scaling to be 1d or 2d, got {scaling.shape}")
            # for process cov, need to map from measures to states:
            scaling = torch.cat([
                scaling[..., [self.measures.index(process.measure)]].repeat(1, process.rank)
                for process in self.processes.values()
            ], dim=-1)
        else:
            # for measure-cov nothing extra to do
            assert cov.shape[-1] == len(self.measures)
        return cov * scaling.unsqueeze(-2) * scaling.unsqueeze(-1)

    def _get_scaling_state(self,
                           multiplier: Optional[torch.Tensor],
                           num_groups: int,
                           like: torch.Tensor) -> Optional[dict[str, torch.Tensor]]:
        """
        The adaptive-scaler's current state, plus the ``multiplier`` it produced for the next step -- for
        ``StateTuple.scaling``. None without adaptive-scaling (or if the scaler doesn't support it).
        """
        if not self.adaptive_scaling:
            return None
        state = self.adaptive_scaling.get_state(num_groups, like=like)
        if state is None:
            return None
        if multiplier is None:  # (no update yet: no scaling)
            multiplier = torch.ones((num_groups, len(self.measures)), dtype=like.dtype, device=like.device)
        return {**state, 'multiplier': multiplier}

    def _get_scaling_multi(self,
                           measured_mean: torch.Tensor,
                           input: torch.Tensor,
                           combo_probs: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        """
        :param combo_probs: If the model has mixture components, the ``(num_groups, num_combos)`` posterior
         combo-probabilities from the update-step. Residuals are then weighted by the probability that each measure
         is in its standard regime, so that residuals explained by a mixture component don't inflate the scaling.
        """
        if self.adaptive_scaling:
            idx = self.measure_covariance.non_empty_idx
            nan_mask = input[..., idx].isnan()
            resid = input[..., idx].nan_to_num() - measured_mean[..., idx]
            if self.mixture is None or combo_probs is None:
                multi = self.adaptive_scaling(resid, nan_mask)
            else:
                weights = self.mixture.get_standard_probs(combo_probs, [self.measures[i] for i in idx])
                multi = self.adaptive_scaling(resid, nan_mask, weights=weights)

            # Handle empty measures (those not in the covariance structure)
            multi_padded = torch.ones_like(input)
            multi_padded[..., idx] = multi
            return multi_padded
        else:
            return None

    def fit(self,
            y: torch.Tensor,
            optimizer: Union[torch.optim.Optimizer, Callable[[Sequence[torch.Tensor]], torch.optim.Optimizer]] = None,
            stopping: Union['Stopping', dict] = None,
            verbose: int = 2,
            callbacks: Sequence[Callable] = (),
            get_loss: Optional[Callable] = None,
            callable_kwargs: Optional[dict[str, Callable]] = None,
            set_initial_values: bool = True,
            **kwargs):
        """
        A high-level interface for fitting a state-space model when all the training data fits in memory. If your data
        does not fit in memory, consider :class:`torchcast.utils.training.StateSpaceTrainer` or tools like pytorch
        lightning.

        :param y: A tensor containing the batch of time-series(es), see :func:`StateSpaceModel.forward()`.
        :param optimizer: The optimizer to use. Can also pass a function which takes the parameters and returns an
         optimizer instance. Default is :class:`torch.optim.LBFGS` with
         ``(line_search_fn='strong_wolfe', max_iter=1, max_eval=25)``.
        :param stopping: Controls stopping/convergence rules; should be a :class:`torchcast.utils.Stopping` instance, or
         a dict of keyword-args to one. Example: ``stopping={'abstol' : .001, 'monitor_params' : True}``
        :param verbose: If True (default) will print the loss and epoch.
        :param callbacks: A list of functions that will be called at the end of each epoch, which take the current
         epoch's loss value.
        :param get_loss: A function that takes the ``Predictions` object and the input data and returns the loss. The
         default is to use the mean negative log-prob (from ``Predictions.log_prob()``). You can use your own function,
         or for small modifications (e.g. including weights) pass an instance of :class:`.LossFun`.
        :param set_initial_values: If True, will set the initial mean to sensible value given ``y``, which helps speed
         up training if the data are not centered. Set to False if you are resuming fit on a partially fitted model.
        :param kwargs: Further keyword-arguments passed to :func:`StateSpaceModel.forward()`; but see also
         ``callable_kwargs``.
        :param callable_kwargs: The kwargs passed to the forward pass are static, but sometimes you want to recompute
         them each iteration -- indeed, this is required in some cases by how pytorch's autograd works. The values in
         this dictionary are no-argument functions that will be called each iteration to recompute the corresponding
         arguments.
        :return: This ``StateSpaceModel`` instance.
        """

        if callable(optimizer):
            optimizer = optimizer([p for p in self.parameters() if p.requires_grad])
        elif optimizer is None:
            optimizer = torch.optim.LBFGS(
                # only pass params that require grad:
                [p for p in self.parameters() if p.requires_grad],
                # see https://discuss.pytorch.org/t/unclear-purpose-of-max-iter-kwarg-in-the-lbfgs-optimizer/65695/4
                max_iter=1,
                # see https://github.com/pytorch/pytorch/pull/161488
                max_eval=25,
                line_search_fn='strong_wolfe'
            )

        if set_initial_values:
            self._set_initial_values(y, verbose=verbose > 1, **kwargs)
            if self.adaptive_scaling:
                self.adaptive_scaling.initialize(y.shape[1])

        _removed = [k for k in ['tol', 'patience', 'max_iter'] if k in kwargs]
        if _removed:
            raise TypeError(
                f"`fit()` no longer takes {_removed}; pass them via `stopping` instead, e.g. "
                f"``stopping={{'abstol': .001, 'patience': 2, 'max_iter': 300}}``."
            )
        if stopping is None:
            stopping = {}
        from torchcast.utils.stopping import Stopping
        if not isinstance(stopping, Stopping):
            stopping = Stopping(**stopping)
        stopping.module = self

        prog = tqdm(disable=True)
        if verbose > 1:
            prog = tqdm()
        callable_kwargs = callable_kwargs or {}

        # precompute nan-groups for forward pass
        isnan = torch.isnan(y)
        kwargs['nan_groups'] = [get_nan_groups(isnan_t) for isnan_t in isnan.unbind(1)]

        # see `last_measured_per_group` in forward docstring
        # todo: duplicate code in ``TimeSeriesDataset.get_durations()``
        any_measured_bool = ~torch.isnan(y).all(2).cpu()
        kwargs['last_measured_per_group'] = torch.as_tensor(
            [np.max(true1d_idx(any_measured_bool[g]).numpy(), initial=0) for g in range(y.shape[0])],
            dtype=torch.int,
            device=y.device
        ) + 1

        if get_loss is None:
            get_loss = LossFun()

        closure = _OptimizerClosure(
            ss_model=self,
            y=y,
            get_loss=get_loss,
            prog=prog,
            callable_kwargs=callable_kwargs,
            optimizer=optimizer,
            stopping=stopping,
            kwargs=kwargs,
        )

        train_loss = float('nan')
        for epoch in range(stopping.max_iter):
            try:
                prog.reset()
                prog.set_description(f"Epoch {epoch:,}; Loss {train_loss:.4}; Convergence {stopping.convergence}")
                optimizer.step(closure)
                # the loss at the parameters the step ended on (``step()`` returns the loss where it started): usually
                # cached, since L-BFGS's line search evaluated that point last; otherwise this evaluates it, and the
                # next step, which starts by evaluating the same point, gets it from the cache.
                train_loss = closure().item()
                for callback in callbacks:
                    callback(train_loss)

                if stopping(train_loss):
                    break
            except KeyboardInterrupt:
                break
            finally:
                optimizer.zero_grad(set_to_none=True)

        return self

    @property
    def is_nonlinear(self) -> bool:
        return any(not p.linear_measurement for p in self.processes.values()) or self.measure_funs

    @property
    def mc_sampling(self) -> FixedWhiteNoise:
        if self._mc_sampling is None:
            warn(
                "Model requires monte-carlo sampling; will use 250 samples. You can set to a different value with "
                "``my_model.mc_sampling = X``"
            )
            self.mc_sampling = FixedWhiteNoise(num_samples=250)
        return self._mc_sampling

    @mc_sampling.setter
    def mc_sampling(self, mc_sampling: Union[int, FixedWhiteNoise]):
        if isinstance(mc_sampling, int):
            if self._mc_sampling:  # if already set, passing an int just updates the num_samples, doesnt change seed
                self._mc_sampling.num_samples = mc_sampling
                mc_sampling = self._mc_sampling
            else:
                mc_sampling = FixedWhiteNoise(mc_sampling)
        self._mc_sampling = mc_sampling

    def _generate_predictions(self,
                              preds: Sequence[StateTuple],
                              updates: Optional[Sequence[StateTuple]],
                              measure_covs: torch.Tensor,
                              measurement_model: 'MeasurementModel',
                              nan_groups: Optional[List[Sequence[tuple[torch.Tensor, Optional[torch.Tensor]]]]] = None,
                              **kwargs
                              ) -> 'Predictions':
        if kwargs:
            raise TypeError(f"{type(self).__name__} got unexpected kwargs: {set(kwargs)})")

        return Predictions(
            measurement_model=measurement_model,
            states=preds,
            measure_covs=measure_covs,
            updates=updates,
            mc_white_noise=self.mc_sampling if self.is_nonlinear else None,
            mixture=self.mixture,
        )

    def _prepare_combos(self,
                         kwargs: dict,
                         init_combo_probs: Optional[torch.Tensor],
                         num_groups: int,
                         num_timesteps: int) -> tuple[Optional[torch.Tensor], Optional[Sequence[torch.Tensor]], set]:
        """
        For models with mixture components: see ``MixtureModel.prepare``.

        :return: ``(combo_prior, base_probs, used_keys)``; ``(None, None, set())`` without mixture components.
        """
        if self.mixture is None:
            if init_combo_probs is not None:
                raise ValueError("`initial_state` has `combo_probs`, but this model has no mixture components.")
            return None, None, set()
        return self.mixture.prepare(
            kwargs, init_combo_probs=init_combo_probs, num_groups=num_groups, num_timesteps=num_timesteps
        )

    def _prepare_offset_state(self,
                              init_offset_state: Optional[dict[str, torch.Tensor]],
                              num_groups: int,
                              like: torch.Tensor) -> Optional[dict[str, torch.Tensor]]:
        """
        For models whose mixture components have an ``adaptive_offset``: their per-group state for the first step,
        continued from ``initial_state`` if it carries one (e.g. from ``get_state_at_times()``), otherwise fresh.
        What ``offset_predictors`` contribute isn't continued: it's recomputed from this call's predictors.

        :return: A dict of ``(num_groups, 2)`` tensors (see :class:`.AdaptiveOffset`), empty if offsets vary by row
         only through ``offset_predictors``; None if no component's offset varies by row.
        """
        if self.mixture is None or not self.mixture.has_row_offsets:
            if init_offset_state is not None:
                raise ValueError(
                    "`initial_state` has an `offset_state`, but this model has no adaptive offsets or offset "
                    "predictors."
                )
            return None
        if init_offset_state is None:
            return self.mixture.get_initial_offset_state(num_groups, like=like)
        expected = {c.qualified_id for c in self.mixture.adaptive_components}
        predicted = {
            self.mixture.PREDICTED_OFFSET_KEY.format(c.qualified_id) for c in self.mixture.offset_predicted_components
        }
        init_offset_state = {k: v for k, v in init_offset_state.items() if k not in predicted}
        if set(init_offset_state) != expected:
            raise ValueError(
                f"`initial_state.offset_state` has {sorted(init_offset_state)}, but expected {sorted(expected)}."
            )
        return {k: v.expand(num_groups, -1) for k, v in init_offset_state.items()}

    def _parse_kwargs(self,
                      num_groups: int,
                      num_timesteps: int,
                      measure_covs: Sequence[torch.Tensor],
                      **kwargs) -> tuple[dict[str, Sequence], dict[str, Sequence], set]:
        """
        Parse keyword arguments into:
        - predict-kwargs (e.g. K or Q)
        - update-kwargs (?)
        - used keys (the kwarg-keys that were used, so later we can confirm nothing was unused)
        """
        predict_kwargs = {}
        update_kwargs = {}

        return predict_kwargs, update_kwargs, set()

    def _standardize_input(self,
                           input: Optional[torch.Tensor],
                           initial_state: tuple[torch.Tensor, torch.Tensor],
                           out_timesteps: Optional[int] = None):

        meanu, covu = initial_state

        if input is None:
            if out_timesteps is None:
                raise RuntimeError("If `input` is None must pass `out_timesteps`")
            inputs = []

            num_groups = meanu.shape[0]

            if covu.shape[0] == 1:
                covu = repeat(covu, times=num_groups, dim=0)
        else:
            if not torch.is_floating_point(input):
                raise ValueError(f"Expected input to be a float tensor, got {input.dtype}")
            if torch.isinf(input).any():
                raise ValueError("input contains infinite values.")
            if len(input.shape) != 3:
                raise ValueError(f"Expected len(input.shape) == 3 (group,time,measure)")
            if input.shape[-1] != len(self.measures):
                raise ValueError(f"Expected input.shape[-1] == {len(self.measures)} (len(self.measures))")

            num_groups = input.shape[0]
            if meanu.shape[0] == 1:
                meanu = meanu.expand(num_groups, -1)
            if covu.shape[0] == 1:
                covu = covu.expand(num_groups, -1, -1)

            inputs = input.unbind(1)
            if out_timesteps is None:
                out_timesteps = len(inputs)
        return meanu, covu, inputs, num_groups, out_timesteps

    def _predict_cov(self,
                     cov: torch.Tensor,
                     transition_mat: torch.Tensor,
                     scaling: torch.Tensor,
                     mask: Optional[torch.Tensor],
                     **kwargs) -> torch.Tensor:
        raise NotImplementedError

    def _update_step_with_nans(self,
                               input: torch.Tensor,
                               mean: torch.Tensor,
                               cov: torch.Tensor,
                               measured_mean: torch.Tensor,
                               measure_mat: torch.Tensor,
                               measure_cov: torch.Tensor,
                               nan_groups: Optional[Sequence[tuple[torch.Tensor, Optional[torch.Tensor]]]] = None,
                               combo_prior: Optional[torch.Tensor] = None,
                               offset_multipliers: Optional[torch.Tensor] = None,
                               **kwargs) -> StateTuple:
        """
        Calls ``_update_step()`` once for each group of rows sharing a pattern of missing measures, with the
        measurement tensors subset to the observed measures.

        :param combo_prior: If the model has mixture components, a ``(num_groups, num_combos)`` tensor of prior
         combo-probabilities.
        :param offset_multipliers: If any mixture component has an ``adaptive_offset``, a ``(num_groups,
         num_adaptive_components)`` tensor of per-group multipliers on their offsets.
        :return: A ``StateTuple``. If ``combo_prior`` was passed, its ``combo_probs`` is the posterior (rows with no
         observed measures keep their prior).
        """
        if combo_prior is not None:
            kwargs['combo_prior'] = combo_prior
        if offset_multipliers is not None:
            kwargs['offset_multipliers'] = offset_multipliers

        if nan_groups is None:
            nan_groups = get_nan_groups(torch.isnan(input))
        if len(nan_groups) == 1:
            group_idx, masks = nan_groups[0]
            if len(group_idx) == len(input) and masks is None:
                # no nans, no masking:
                return _as_state_tuple(self._update_step(
                    input=input,
                    mean=mean,
                    cov=cov,
                    measured_mean=measured_mean,
                    measure_mat=measure_mat,
                    measure_cov=measure_cov,
                    **kwargs
                ))
        elif not len(nan_groups):
            # all nans, nothing to do:
            return StateTuple(mean, cov, combo_probs=combo_prior)

        new_mean = mean.clone()
        new_cov = cov.clone()
        new_combo_post = None if combo_prior is None else combo_prior.clone()
        for groups, masks in nan_groups:
            masked = self._mask_mats(
                groups,
                masks,
                input=input,
                measured_mean=measured_mean,
                measure_mat=measure_mat,
                measure_cov=measure_cov,
                **kwargs
            )
            if combo_prior is not None:
                # handled here, since `_mask_mats` only subsets extra kwargs when masks is None:
                masked['combo_prior'] = combo_prior[groups]
            if offset_multipliers is not None:
                masked['offset_multipliers'] = offset_multipliers[groups]

            state = _as_state_tuple(self._update_step(
                mean=mean[groups],
                cov=cov[groups],
                **masked,
                **{k: v for k, v in kwargs.items() if k not in masked}
            ))
            new_mean[groups], new_cov[groups] = state
            if new_combo_post is not None:
                new_combo_post[groups] = state.combo_probs
        return StateTuple(new_mean, new_cov, combo_probs=new_combo_post)

    def _mask_mats(self,
                   groups: torch.Tensor,
                   masks: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
                   **kwargs) -> dict[str, torch.Tensor]:
        out = {}
        if masks is None:
            for nm, mat in kwargs.items():
                out[nm] = mat[groups]
        else:
            val_idx, m1d, m2d = masks
            out['val_idx'] = val_idx
            for nm, mat in kwargs.items():
                if nm in ('input', 'measured_mean', 'measure_mat'):
                    out[nm] = mat[m1d]
                elif nm == 'measure_cov':
                    out[nm] = mat[m2d]
        return out

    def _update_step(self,
                     input: torch.Tensor,
                     mean: torch.Tensor,
                     cov: torch.Tensor,
                     measured_mean: torch.Tensor,
                     measure_mat: torch.Tensor,
                     measure_cov: torch.Tensor,
                     val_idx: Optional[torch.Tensor] = None,
                     **kwargs) -> 'StateTuple':
        """
        :param input: A (n_groups, n_measures) tensor of observations.
        :param mean: A (n_groups, n_states) tensor for the state-means.
        :param cov: A (n_groups, n_states, n_states) tensor for the state-cov.
        :param measured_mean: A (n_groups, n_measures) tensor for the measured-mean (state-mean converted to measurement
         -space).
        :param measure_mat: A (n_groups, n_measures, n_states) tensor for converting state tensors to
         measurement-space.
        :param measure_cov: A (n_groups, n_measures, n_measures) tensor with measurement covariance.
        :param val_idx: An optional indexing tensor. If not None, this indicates which dims from the original state
         were selected for this update (with the others presumably getting dropped in ``_update_step_with_nans``). If
         None then nothing was dropped. Useful if you want to know (e.g.) which measures are being used in the current
         call to _update_step().
        :return: A StateTuple capturing the updated mean/cov.
        """
        raise NotImplementedError

    @staticmethod
    def _mean_update(mean: torch.Tensor, K: torch.Tensor, resid: torch.Tensor) -> torch.Tensor:
        return mean + (K @ resid.unsqueeze(-1)).squeeze(-1)

    def _set_initial_values(self, y: torch.Tensor, verbose: bool = True, **kwargs):
        intercept_proceses = {}
        for process in self.processes.values():
            if process.intercept_state_element:
                if process.measure in intercept_proceses:
                    warn(
                        f"Multiple processes have intercept_state_element for measure '{process.measure}'; "
                        f"will not set initial values."
                    )
                    return
                intercept_proceses[process.measure] = process

        for measure in self.measures:
            if measure not in intercept_proceses:
                warn(
                    f"No process has `intercept_state_element` for measure '{measure}'; "
                    f"will not set initial values."
                )
                return

        for measure, process in intercept_proceses.items():
            value = self._get_good_initial_value_from_y(y, measure, **kwargs)
            if verbose:
                print(
                    f"For measure {measure}, setting initial value by setting "
                    f"'{process.id}.{process.intercept_state_element}' to {value:.4f}"
                )
            process.update_intercept(value)

    @torch.no_grad()
    def _get_good_initial_value_from_y(self,
                                       y: torch.Tensor,
                                       measure: str,
                                       **kwargs) -> torch.Tensor:

        midx = self.measures.index(measure)
        mean = torch.nanmean(y[..., midx])
        measure_fun = self.measure_funs.get(measure, None)
        if measure_fun:
            return measure_fun.inverse_transform(mean)
        return mean

    def _prepare_initial_state(self,
                               initial_state: Union[tuple[torch.Tensor, torch.Tensor], torch.Tensor, None],
                               start_offsets: Optional[Sequence] = None) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(initial_state, torch.Tensor):
            initial_state = (initial_state, None)

        if initial_state is None:
            init_mean = (p.get_initial_mean(start_offsets) for p in self.processes.values())
            init_mean = [m if len(m.shape) == 2 else m.expand(1, -1) for m in init_mean]
            ngroups = max(m.shape[0] for m in init_mean)
            init_mean = torch.cat([m.expand(ngroups, -1) for m in init_mean], -1)
            init_cov = self._default_initial_cov()
        else:
            # TODO: we don't call `get_initial_mean` when initial_state is passed...
            #   this makes sense in some contexts -- e.g. a seasonal process from a previous call to forward() --
            #   but it is also bad in some contexts -- e.g. we have a model that predicts initial state, but we still
            #   need seasonal processes to evolve it.
            init_mean, init_cov = initial_state
            if len(init_mean.shape) != 2:
                raise ValueError(
                    f"Expected ``init_mean`` to have two-dimensions for (num_groups, state_dim), got {init_mean.shape}"
                )
            if init_cov is None:
                init_cov = self._default_initial_cov()
            if len(init_cov.shape) != 3:
                raise ValueError(
                    f"Expected ``init_cov`` to be 3-D with (num_groups, state_dim, state_dim), got {init_cov.shape}"
                )

        return init_mean, init_cov

    def _default_initial_cov(self) -> torch.Tensor:
        # the initial covariance is parameterized relative to the measure-scale. note this scaling only applies to the
        # default: a user-supplied cov (e.g. from ``get_state_at_times()``) is already on the right scale.
        init_cov = self.initial_covariance({}, num_groups=1, num_times=1, _ignore_input=True)[:, 0]
        return self._apply_cov_scaling(init_cov, scaling=self._get_measure_scaling(), is_process_cov=True)

    def _get_measure_scaling(self) -> torch.Tensor:
        mcov = self.measure_covariance({}, num_groups=1, num_times=1, _ignore_input=True)[0, 0]
        # need unbind->modify->stack to avoid modified-inplace error
        measure_diag = list(mcov.diagonal(dim1=-2, dim2=-1).unbind(0))
        # replace 0 with 1 in empties:
        for idx in self.measure_covariance.empty_idx:
            measure_diag[idx] = torch.as_tensor(1, device=mcov.device, dtype=mcov.dtype)
        return torch.stack(measure_diag).sqrt()  # careful to only take sqrt *after* removing the zero!

    @property
    def state_rank(self) -> int:
        return sum(p.rank for p in self.processes.values())

    def get_laplace_mvnorm(self,
                           y: torch.Tensor,
                           get_loss: Optional[Callable] = None,
                           **kwargs) -> tuple[torch.distributions.MultivariateNormal, List[str]]:
        """
        :param y: observed data
        :param get_loss: A function that takes the ``Predictions`` object and the input data and returns the loss; note
         that unlike in :func:`fit()`, this function should return the summed loss (not mean). Default is just
         ``-pred.log_prob(y).sum()``, but you can override (e.g. for weights). The most convenient way to override is
         with :class:`.LossFun`
        :param kwargs: Keyword-arguments to the forward pass.
        :return: The multivariate normal distribution for the Laplace approximation, and the corresponding names of the
         parameters.
        """
        if not get_loss:
            get_loss = LossFun(reduce='sum')

        pred = self(y, **kwargs)
        loss = get_loss(pred, y)

        all_params = []
        all_param_names = []
        for nm, par in self.named_parameters():
            if not par.requires_grad:
                continue
            all_param_names.extend(f'{nm}[{i}]' for i in range(par.numel()))
            all_params.append(par)
        # TODO: any way to verify reshape(-1) matches internals of hessian?
        means = torch.cat([p.reshape(-1) for p in all_params])

        hess = hessian(output=loss.squeeze(), inputs=all_params, allow_unused=True, progress=False)

        # create mvnorm for laplace approx:
        with torch.no_grad():
            try:
                mvnorm = torch.distributions.MultivariateNormal(
                    means, precision_matrix=hess, validate_args=True
                )
            except (RuntimeError, ValueError) as e:
                warn(
                    f"Unable to get valid covariance from optimized parameters (see error below)."
                    f"If you haven't already tried, scale your data, and fit the model with ``monitor_params=True`` "
                    f"(see the ``stopping`` argument of ``fit()``)."
                    f"\n{str(e)}"
                )
                fake_cov = torch.diag(torch.diag(hess).pow(-1).clip(min=1E-5))
                mvnorm = torch.distributions.MultivariateNormal(means, covariance_matrix=fake_cov)

        return mvnorm, all_param_names

    @torch.no_grad()
    def simulate(self,
                 out_timesteps: int,
                 initial_state: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
                 start_offsets: Optional[Sequence] = None,
                 num_sims: int = 1,
                 num_groups: Optional[int] = None,
                 generator: Optional[torch.Generator] = None,
                 **kwargs):
        """
        Generate simulated state-trajectories from your model.

        For models with mixture components, the regimes are simulated too: at each timestep, a regime-combo is drawn
        from the combo-prior given the trajectory so far (so stickiness and latent classes carry over), and the
        output's ``combo_probs`` are these (one-hot) draws. So e.g. ``sample()`` on the output uses the simulated
        regimes.

        :param out_timesteps: The number of timesteps to generate in the output.
        :param initial_state: The initial state of the system: a tuple of `mean`, `cov`. Can be obtained from previous
         model-predictions by calling ``get_state_at_times()`` on the output predictions.
        :param start_offsets: If your model includes seasonal processes, then these needs to know the start-time for
         each group in ``initial_state``. If you passed ``dt_unit`` when constructing those processes, then you should
         pass an array of datetimes here, otherwise an array of ints. If there are no seasonal processes you can omit.
        :param num_sims: The number of state-trajectories to simulate per group. The output will be laid out in blocks
         (e.g. if there are 10 groups, the first ten elements of the output are sim 1, the next 10 elements are sim 2,
         etc.). Tensors associated with this output can be reshaped with ``tensor.reshape(num_sims, num_groups, ...)``.
        :param num_groups: The number of groups; if `None` will be inferred from the shape of `initial_state` and/or
         ``start_offsets``.
        :param generator: An optional :class:`torch.Generator` for the simulation's draws, for reproducibility.
        :param kwargs: Further arguments passed to the `processes`.
        :return: A :class:`.Predictions` object whose states are the simulated ones (with zero covariance, up to a
         small jitter), so e.g. its ``means`` are the measured-means of the trajectories, and :func:`Predictions.sample`
         draws observations around them. (With ``include_updates_in_output=True``, the ``update_*`` attributes are the
         same states.) For models with mixture components, the regimes are simulated too: each timestep's
         ``combo_probs`` are one-hot, for the simulated regime-combo (drawn from the prior given the previous one), so
         :func:`Predictions.sample` draws observations in that regime.
        """

        if num_groups is not None:
            if start_offsets is not None and len(start_offsets) != num_groups:
                raise ValueError("Expected `len(start_offsets) == num_groups` (or num_groups=None)")
            if isinstance(initial_state, torch.Tensor):
                initial_state = (initial_state, None)
            if initial_state is None:
                initial_state = self._prepare_initial_state(initial_state, start_offsets=start_offsets)
                initial_state = (repeat(x, times=num_groups, dim=0) for x in initial_state)
            elif len(initial_state[0]) != num_groups:
                raise ValueError("Expected `initial_state` to have first dimension equal to `num_groups`")

        return self(
            start_offsets=start_offsets,
            out_timesteps=out_timesteps,
            initial_state=initial_state,
            simulate=num_sims,
            generator=generator,
            **kwargs
        )


class LossFun:
    """
    Useful for customizing the loss in your model's ``fit()`` calls. For example,
    ``my_model.fit(get_loss=LossFun(weights=my_weights))``.

    :param weights: A num_groups X num_times tensor of weights.
    :param reduce: Can be 'mean', 'sum', or None.
    """

    def __init__(self, weights: Optional[torch.Tensor] = None, reduce: Optional[str] = 'mean'):
        self.weights = weights
        self.nan_groups_flat = None
        self.reduce = reduce

    def __call__(self, pred: 'Predictions', y: torch.Tensor) -> torch.Tensor:
        if self.nan_groups_flat is None:
            self.nan_groups_flat = get_nan_groups(torch.isnan(y).reshape(-1, y.shape[-1]))

        neg_log_prob = -pred.log_prob(y, weights=self.weights, nan_groups_flat=self.nan_groups_flat)
        if not self.reduce:
            return neg_log_prob
        if self.reduce == 'mean':
            return torch.mean(neg_log_prob)
        if self.reduce == 'sum':
            return torch.sum(neg_log_prob)
        raise ValueError(f"Unrecognized `reduce` {self.reduce}")


class _OptimizerClosure:
    # what an unusable evaluation (invalid covariances, or a non-finite loss) returns: far above any real loss, so a
    # line search backs off from it, but finite (see ``__call__``)
    BAD_LOSS = 1e10

    def __init__(self,
                 ss_model: StateSpaceModel,
                 y: torch.Tensor,
                 optimizer: torch.optim.Optimizer,
                 prog: tqdm,
                 stopping: 'Stopping',
                 kwargs: dict,
                 callable_kwargs: dict[str, Callable],
                 get_loss: Callable):
        self.ss_model = ss_model
        self.y = y
        self.optimizer = optimizer
        self.prog = prog
        self.stopping = stopping
        self.kwargs = kwargs
        self.callable_kwargs = callable_kwargs
        self.get_loss = get_loss
        self._bad_count = 0
        self._max_bad_count = self.optimizer.param_groups[0].get('max_eval', 10)
        self._params = [p for group in self.optimizer.param_groups for p in group['params']]
        self._cache = None  # (flat params, loss, grads) of the last successful evaluation
        self.num_evals = 0

    def _flat_params(self) -> torch.Tensor:
        return torch.cat([p.detach().reshape(-1) for p in self._params])

    def __call__(self):
        # L-BFGS with ``max_iter=1`` (as ``fit()`` uses it, to check stopping each iteration) starts every ``step()`` by
        # evaluating the current parameters, which are almost always where the previous step's line search evaluated
        # last: serve that from the cache instead of another forward/backward pass. The loss only depends on the
        # parameters here (fixed data; monte-carlo noise is fixed too), so an exact match is the same evaluation.
        flat_params = self._flat_params()
        if self._cache is not None and torch.equal(self._cache[0], flat_params):
            _, loss, grads = self._cache
            for p, g in zip(self._params, grads):
                p.grad = None if g is None else g.clone()
            return loss.clone()

        self.optimizer.zero_grad()
        self.kwargs.update({k: v() for k, v in self.callable_kwargs.items()})

        try:
            pred = self.ss_model(self.y, **self.kwargs)
            loss = self.get_loss(pred, self.y)
            if not torch.isfinite(loss):
                # a non-finite loss is as unusable as invalid covs: e.g. an L-BFGS line search's first trial step can
                # overshoot so far that the loss overflows (in float32, to inf or nan). nan is the dangerous one: every
                # comparison with it is False, so the line search can *accept* the point, and the fit is lost.
                raise torch.linalg.LinAlgError(f"non-finite loss ({loss.item()})")
        except torch.linalg.LinAlgError:
            # linalgerror means bad covs (or a non-finite loss, above). most common case is LBFGS line-search, which
            # will respond to a very large loss by back-tracking and trying a different (hopefully more stable)
            # parameter proposal. the loss is large but finite, with zero gradients: an *infinite* loss breaks the
            # strong-wolfe line search's cubic interpolation (inf - inf), whose next trial step is then nan.
            # for simpler optimizers, will stall out and falsely converge, but that would have happened anyways.
            self._bad_count += 1
            if self._bad_count > self._max_bad_count:
                raise RuntimeError(
                    "Optimizer cannot find a region of param-space where all covs are valid. "
                    "Try again, potentially with a lower learning-rate."
                )
            for p in self._params:
                p.grad = torch.zeros_like(p)
            return torch.tensor(self.BAD_LOSS)
        self._bad_count = 0

        loss.backward()
        self.num_evals += 1
        self._cache = (flat_params,
                       loss.detach().clone(),
                       [None if p.grad is None else p.grad.detach().clone() for p in self._params])
        self.prog.update()
        self.prog.set_description(
            f"Epoch {self.stopping.epoch:,}; Loss {loss.item():.4}; Convergence {self.stopping.convergence}"
        )
        return loss
