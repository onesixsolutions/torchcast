import itertools
import math
from typing import Sequence, Optional, Mapping, Union

import torch

from torchcast.mixture import LatentClass, MixtureComponent, StandardRegime, StickyTransition
from torchcast.mixture.class_transition import ClassTransition
from torchcast.mixture.regime_transition import RegimeTransition

RegimeType = Union[StandardRegime, MixtureComponent]

# a floor on a latent class's probability-mass, when dividing by it (see ``MixtureModel._split_classes``): its cube is
# still representable in float32 (whose smallest normal is ~1e-38)
_CLASS_MASS_FLOOR = 1e-12


class MixtureModel(torch.nn.Module):
    """
    Experimental. Mixture components for a state-space model: pass as the ``mixture`` argument of
    :class:`.KalmanFilter` (or :class:`.BinomialFilter`). Owns the :class:`MixtureComponent` objects, the
    :class:`RegimeTransition`, and the fixed table of regime-combos.

    A combo is a tuple with one entry per mixture measure (in the order of ``self.mixture_measures``): one of that
    measure's regimes (see :func:`get_regimes`) -- its :class:`.StandardRegime`, or one of its components. Measures
    without components are always in the standard regime, and do not appear in the table. The first combo is always
    all-standard.

    :param components: The mixture components. Mixture measures are ordered by their first appearance here.
    :param transition: A :class:`RegimeTransition`, controlling how combo-probabilities evolve over time. Defaults to
     :class:`StickyTransition`.
    :param joseph_form: Whether the update-step for the *non-standard* regime-combos (those with any measure in a
     component's regime) uses the Joseph form of the covariance update. (The standard regime's update follows the
     model's ``joseph_form``.) With mixtures, the update runs once for each regime-combo, and the Joseph form's
     intermediate results (kept for the backward pass) can dominate memory-use during training; ``False`` uses the
     simpler ``P - K @ H @ P`` instead -- less memory (and compute), but less numerically robust. The non-standard
     combos are the safer place for this: a component's extra variance makes their update better-conditioned, and
     their covariances only matter in proportion to their posterior probability. Default True.
    :param classes: Optional :class:`LatentClass` objects (at least two): latent classes of groups, each with its own
     base-rate for each component (a discrete random effect on the base-rates). Default None (no classes; i.e. one).
     With ``K`` classes, the table of combos is the ``core_combos`` repeated once per class (class-major: the first
     ``len(core_combos)`` combos are in the first class, and so on; the class id is the last part of each of
     ``self.labels``), and the base-rates are learned per class: each component's logit gets a per-class offset, and
     the classes have prior logits (both fixed at 0 for the first class, for identifiability). Otherwise the classes
     are the same: the ``transition`` is shared, applied within each class with that class's base-rates
     (see :class:`RegimeTransition`), so its ``num_combos`` is the number of combos per class
     (``len(self.core_combos)``); and groups never change class, unless there's a ``class_transition``. The initial
     values come from each class's
     ``membership_prob_init`` and ``relative_rate_init``; the latter is required for all but the first class, since
     otherwise the classes would be symmetric. Only the bookkeeping of combo-probabilities grows with ``K``: combos
     with the same observable regimes share a state-update and likelihood (see :func:`get_effective_combos`). Use
     ``Predictions.latent_class_probs`` for the posterior probability of each class.
    :param class_transition: Optional, with ``classes``: a :class:`ClassTransition` (e.g. a
     :class:`StickyClassTransition`), letting groups change class over time. Without it (the default), a group's
     class is fixed, so its posterior over classes accumulates evidence over all of its timesteps and can't follow a
     group whose behavior changes.
    """

    def __init__(self,
                 components: Sequence[MixtureComponent],
                 transition: Optional[RegimeTransition] = None,
                 joseph_form: bool = True,
                 classes: Optional[Sequence[LatentClass]] = None,
                 class_transition: Optional[ClassTransition] = None):
        super().__init__()
        if not components:
            raise ValueError("`components` cannot be empty.")

        by_measure = {}
        for component in components:
            by_measure.setdefault(component.measure, []).append(component)
        for measure, comps in by_measure.items():
            ids = [c.id for c in comps]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Mixture components must have unique ids within a measure, but '{measure}' got {ids}")

        self.mixture_measures = list(by_measure)  # TODO: just rename to 'measures' after 55 is merged
        self.components = torch.nn.ModuleList([c for m in self.mixture_measures for c in by_measure[m]])
        self._components_by_id = {c.qualified_id: c for c in self.components}
        # (not in `components`: they have no parameters, but their buffers should follow `.to()`)
        self.standard_regimes = torch.nn.ModuleList([StandardRegime(m) for m in self.mixture_measures])
        self.joseph_form = joseph_form

        self.classes = list(classes or [])
        self.num_classes = max(len(self.classes), 1)

        # each combination of one regime per measure. (with latent classes, the full table of combos is these,
        # repeated for each class -- see ``labels``.)
        self.core_combos = list(itertools.product(*[self.get_regimes(m) for m in self.mixture_measures]))

        # a label for each combo (class-major): the id of each measure's regime, then the class id (None without
        # classes), so ``label[:-1]`` is always the regimes:
        class_ids = [c.id for c in self.classes] or [None]
        self.labels: list[tuple[Optional[str], ...]] = [
            (*(r.id for r in combo), class_id) for class_id in class_ids for combo in self.core_combos
        ]

        component_ids = [c.qualified_id for c in self.components]
        self._validate_latent_classes(classes, component_ids=component_ids)
        self._class_prior_logits, self._class_regime_offsets = self._init_latent_class_attrs(classes, component_ids)

        if transition is None:
            transition = StickyTransition(num_combos=self._num_core_combos)
        elif transition.num_combos != self._num_core_combos:
            per_class = " per class" if self.has_classes else ""
            raise ValueError(
                f"`transition` has {transition.num_combos} combos, but expected {self._num_core_combos}{per_class}"
            )
        self.transition = transition

        if class_transition is not None:
            if not self.has_classes:
                raise ValueError("`class_transition` requires `classes`.")
            if class_transition.num_classes != self.num_classes:
                raise ValueError(
                    f"`class_transition` has {class_transition.num_classes} classes, but `classes` has "
                    f"{self.num_classes}."
                )
        self.class_transition = class_transition

    def get_next_prior(self, posterior: torch.Tensor, base_probs: torch.Tensor) -> torch.Tensor:
        """
        The combo-prior at the next timestep: ``self.transition`` applied to the combo-posterior. With latent
        classes, it's applied within each class (see :class:`RegimeTransition`), so the probability of each class is
        unchanged -- unless there's a ``class_transition``, which first moves probability between the classes (each
        combo's regimes carried over).

        :param posterior: A ``(num_groups, num_combos)`` tensor of combo-probabilities at the current timestep.
        :param base_probs: A ``(num_combos,)`` or ``(num_groups, num_combos)`` tensor, for the next timestep.
        :return: A ``(num_groups, num_combos)`` tensor of combo-probabilities at the next timestep.
        """
        if not self.has_classes:
            return self.transition(posterior, base_probs)
        # (getattr: models pickled before class transitions existed have fixed classes)
        class_transition = getattr(self, 'class_transition', None)
        if class_transition is not None:
            posterior = class_transition(self._by_class(posterior), self._class_log_prior).flatten(-2)
        class_mass, within = self._split_classes(posterior)
        _, within_base = self._split_classes(base_probs.expand_as(posterior))
        return self._merge_classes(class_mass, self.transition(within, within_base))

    def _initial_combo_probs(self, base_probs: torch.Tensor, num_groups: int) -> torch.Tensor:
        """
        The transition's ``initial()`` (within each class, with latent classes).
        """
        if not self.has_classes:
            return self.transition.initial(base_probs, num_groups)
        class_mass, within_base = self._split_classes(base_probs.expand(num_groups, -1))
        return self._merge_classes(class_mass, self.transition.initial(within_base, num_groups * self.num_classes))

    def validate(self, measures: Sequence[str], non_gaussian_measures: Sequence[str] = ()) -> None:
        """
        Called by the :class:`.StateSpaceModel`. Mixture measures must be measures of the model, with a gaussian
        likelihood.

        :param measures: The model's measures.
        :param non_gaussian_measures: Measures whose likelihood isn't gaussian (e.g. the binary measures of a
         :class:`.BinomialFilter`).
        """
        for component in self.components:
            if component.measure not in measures:
                raise ValueError(
                    f"MixtureComponent '{component.id}' has measure '{component.measure}' not in `measures`"
                )
        for measure in self.mixture_measures:
            if measure in non_gaussian_measures:
                raise ValueError(
                    f"Mixture components are not yet supported for '{measure}', which has a non-gaussian likelihood."
                )

    @property
    def num_combos(self) -> int:
        """The number of regime-combos: ``len(core_combos)``, times the number of latent classes."""
        return self._num_core_combos * self.num_classes

    def get_regimes(self, measure: str) -> list[RegimeType]:
        """
        :param measure: A mixture measure.
        :return: The measure's regimes: its :class:`.StandardRegime`, then its components.
        """
        k = self.mixture_measures.index(measure)
        return [self.standard_regimes[k]] + [c for c in self.components if c.measure == measure]

    def get_base_probs(self, component_X: Optional[Mapping[str, torch.Tensor]] = None) -> torch.Tensor:
        """
        See ``_get_log_base_probs()``.
        """
        return self._get_log_base_probs(component_X).exp()

    def _get_log_base_probs(self, component_X: Optional[Mapping[str, torch.Tensor]] = None) -> torch.Tensor:
        """
        Get the log-probability of each combo of regimes (like ``(measure1='standard', measure2='weird')``). This is
        just the product (the sum, on the log-scale) of each independent regime probability, which can be predicted by a
        model-matrix, ``component_X``.

        :param component_X: Required if any components have predictors: the output of ``_get_component_X()`` (keyed
         by ``qualified_id``), or slices of it (e.g. for one timestep), all with the same leading dims.
        :return: The log long-run probability of each combo: a ``(num_combos,)`` tensor, or with predictors
         ``(*leading_dims, num_combos)``. Regimes are independent across measures; within a measure, the standard
         regime has logit 0 and each component has its own logit. With latent classes, this is the log prior
         probability of the combo's class, plus the log-probability of its regimes given the class (whose logits add
         the class's offsets to the components' logits).
        """
        component_X = component_X or {}

        # per measure: get the log-probability of each of its regimes by softmaxing across its logits:
        log_probs_per_regime = {}
        for measure in self.mixture_measures:
            regime_names, regime_logits = zip(*[
                (r.qualified_id, r.get_logit(component_X.get(r.qualified_id)))
                for r in self.get_regimes(measure)
            ])
            if self.has_classes:
                # take each regime-logit and create a different logit per class (i.e. gains a num_classes dim), shifted
                # by that class's (log-odds) offset:
                regime_logits = self._expand_regime_logits_for_classes(regime_names, regime_logits)

            regime_log_probs = torch.log_softmax(torch.stack(torch.broadcast_tensors(*regime_logits), -1), -1)
            log_probs_per_regime.update(zip(regime_names, regime_log_probs.unbind(-1)))

        # now that we have probs for each regime individually, we compute the probability of each *combo* of regimes.
        # we treat them as independent here, so it's just the product (sum on the log-scale)
        logs_probs_per_combo = [sum(log_probs_per_regime[r.qualified_id] for r in combo) for combo in self.core_combos]
        log_probs = torch.stack(logs_probs_per_combo, -1)
        if not self.has_classes:
            return log_probs

        # in the ``has_classes`` case:
        # - first we gained the num_classes trailing dim (``_expand_regime_logits_for_classes`` above)
        # - then we gained a num_core_combos dim with the stack(logs_probs_per_combo, -1) a few lines above.
        # ... so now the chain rule, log p(class) + log p(combo | class) = log p(combo, class), then reshape back into
        # class-major format: (..., num_classes, num_core_combos) -> (..., num_combos)
        return (self._class_log_prior.unsqueeze(-1) + log_probs).flatten(-2)

    def get_effective_combos(self, measures: Sequence[str]) -> tuple[list[tuple[str, ...]], torch.Tensor]:
        """
        When only a subset of measures is observed, combos that differ only in unobserved measures are
        indistinguishable (they imply the same likelihood and the same state-update). So each 'effective' combo (aka a
        hypothesis) stands for one or more combos: those that are indistinguishable given ``measures``.

        :param measures: The measures observed.
        :return: A tuple of two items. The first is a list of the unique 'effective' combos -- each a tuple of the
         ``qualified_id`` of each component that's in effect, i.e. for the observed measures that are in a
         non-standard regime; the first is always the empty tuple (all-standard). The second is a ``(num_combos,)``
         long tensor mapping each combo to its effective combo (an index into the first item). The class doesn't
         affect the likelihood or state-update, so each class's combos map to the same effective combos.
        """
        effective: list[tuple[str, ...]] = [()]
        mapping = []
        for combo in self.core_combos:
            eff = tuple(r.qualified_id for r in combo if not r.is_standard and r.measure in measures)
            if eff not in effective:
                effective.append(eff)
            # if it was added on an earlier iter, ``mapping`` tells us where to find the ith combo in ``effective``
            mapping.append(effective.index(eff))
        return effective, self.repeat_per_class(torch.as_tensor(mapping, dtype=torch.long))

    def get_combo_offsets(self,
                          components: tuple[str, ...],
                          measures: Sequence[str],
                          like: torch.Tensor,
                          multipliers: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        :param components: The ``qualified_id`` of each component that's in effect.
        :param measures: The (observed) measures.
        :param like: A tensor whose dtype/device to use.
        :param multipliers: For components whose offset varies by row (an ``adaptive_offset`` or
         ``offset_predictors``): a ``(..., len(row_offset_components))`` tensor of multipliers on their offsets (see
         :func:`get_offset_multipliers`). Without it, every row gets the global offset.
        :return: Two tensors: the offset to the measured-mean, ``(num_measures,)`` or, if any component in effect
         varies by row, ``(..., num_measures)``; and the ``(num_measures,)`` variance to add to the measurement-noise.
        """
        zero = torch.zeros((), dtype=like.dtype, device=like.device)
        shift, extra_var = [zero] * len(measures), [zero] * len(measures)
        for qualified_id in components:
            component = self._components_by_id[qualified_id]
            midx = measures.index(component.measure)
            shift[midx], extra_var[midx] = component.offset, component.extra_var
            if multipliers is not None and qualified_id in self._row_offset_idx:
                shift[midx] = component.offset * multipliers[..., self._row_offset_idx[qualified_id]]
        return torch.stack(torch.broadcast_tensors(*shift), -1), torch.stack(extra_var)

    def get_combo_update_weights(self,
                                 components: tuple[str, ...],
                                 measures: Sequence[str],
                                 like: torch.Tensor) -> Optional[torch.Tensor]:
        """
        How much each measure's observation updates the state under a combo (see ``MixtureComponent``'s
        ``update_weight``).

        :param components: The ``qualified_id`` of each component that's in effect.
        :param measures: The (observed) measures.
        :param like: A tensor whose dtype/device to use.
        :return: A ``(num_measures,)`` tensor of weights (1 for measures in the standard regime), or None if they're
         all 1.
        """
        weights = [1.] * len(measures)
        for qualified_id in components:
            component = self._components_by_id[qualified_id]
            # (getattr: components pickled before update weights existed update fully)
            weights[measures.index(component.measure)] = getattr(component, 'update_weight', 1.)
        if all(w == 1 for w in weights):
            return None
        return torch.as_tensor(weights, dtype=like.dtype, device=like.device)

    # offsets that vary by row -------------------------------:
    # A component's offset varies by group with an ``adaptive_offset``, and by group and timestep with
    # ``offset_predictors``. Either way it's the global offset times a positive multiplier, and both ride in the
    # ``offset_state`` that the filter carries from step to step (and that ``Predictions`` keeps): the adaptive
    # component's running average under its ``qualified_id``, and the predictors' log-multiplier for the timestep
    # under ``PREDICTED_OFFSET_KEY``. So the filter and the predictions only ever ask for the multipliers.
    # (properties rather than attributes set in ``__init__``, so that models pickled before these existed still
    # work; likewise the ``getattr``, for their components)
    PREDICTED_OFFSET_KEY = '{}:predicted'

    @property
    def offset_predicted_components(self) -> list[MixtureComponent]:
        """The components with ``offset_predictors``, in the order of ``components``."""
        return [c for c in self.components if getattr(c, 'offset_predictors', None)]

    @property
    def row_offset_components(self) -> list[MixtureComponent]:
        """The components whose offset varies by row: an ``adaptive_offset``, ``offset_predictors``, or both."""
        varying = {c.qualified_id for c in self.adaptive_components + self.offset_predicted_components}
        return [c for c in self.components if c.qualified_id in varying]

    @property
    def _row_offset_idx(self) -> dict[str, int]:
        """Each row-offset component's index in ``row_offset_components`` (e.g. in a tensor of multipliers)."""
        return {c.qualified_id: i for i, c in enumerate(self.row_offset_components)}

    @property
    def has_row_offsets(self) -> bool:
        return bool(self.row_offset_components)

    def get_predicted_offsets(self, kwargs: Mapping, num_timesteps: int) -> tuple[dict[str, torch.Tensor], set[str]]:
        """
        For a model's ``forward()``: what each component's ``offset_predictors`` multiply its offset by, on the log
        scale, for every timestep.

        :param kwargs: The ``forward()`` kwargs, which include the offsets' predictors.
        :return: A dict mapping ``PREDICTED_OFFSET_KEY`` (formatted with the component's ``qualified_id``) to a
         ``(num_groups, num_timesteps, 1)`` tensor, for merging into the ``offset_state`` a timestep at a time; and
         the kwargs used.
        """
        out, used = {}, set()
        for component in self.offset_predicted_components:
            name = component.offset_model_mat_kwarg_name
            key = f'{component.id}__{name}'
            if key not in kwargs:
                key = name
            if key not in kwargs:
                raise TypeError(
                    f"MixtureComponent '{component.id}' has offset_predictors, so expected a `{name}` (or "
                    f"`{component.id}__{name}`) keyword-argument."
                )
            X = kwargs[key]
            if X.ndim != 3 or X.shape[-1] != len(component.offset_predictors):
                raise ValueError(
                    f"Expected `{key}` to have shape (num_groups, num_timesteps, {len(component.offset_predictors)}) "
                    f"for MixtureComponent '{component.id}', got {tuple(X.shape)}."
                )
            if X.shape[1] < num_timesteps:
                raise ValueError(
                    f"The offset predictors of MixtureComponent '{component.id}' have {X.shape[1]} timesteps, but "
                    f"expected (at least) {num_timesteps}."
                )
            log_multiplier = component.get_log_offset_multiplier(X).unsqueeze(-1)
            out[self.PREDICTED_OFFSET_KEY.format(component.qualified_id)] = log_multiplier
            used.add(key)
        return out, used

    @property
    def adaptive_components(self) -> list[MixtureComponent]:
        """The components with an ``adaptive_offset``, in the order of ``components``."""
        return [c for c in self.components if getattr(c, 'adaptive_offset', None) is not None]

    @property
    def has_adaptive_offsets(self) -> bool:
        return bool(self.adaptive_components)

    def get_initial_offset_state(self, num_groups: int, like: torch.Tensor) -> Optional[dict[str, torch.Tensor]]:
        """
        The per-group state of each component with an ``adaptive_offset``, before any history (every group at the
        global offset).

        :return: A dict mapping each adaptive component's ``qualified_id`` to its ``(num_groups, 2)`` state; or None if
         no component's offset varies by row. With ``offset_predictors`` only, the dict starts empty: the filter adds
         each timestep's predicted part.
        """
        if not self.has_row_offsets:
            return None
        return {
            c.qualified_id: c.adaptive_offset.get_initial_state(num_groups, like=like) for c in self.adaptive_components
        }

    def get_offset_multipliers(self, offset_state: Optional[dict[str, torch.Tensor]]) -> Optional[torch.Tensor]:
        """
        :param offset_state: A state from :func:`get_initial_offset_state` or :func:`update_offset_state`, with the
         timestep's predicted part if any component has ``offset_predictors``; its tensors can have any leading dims,
         e.g. ``(num_groups, num_timesteps, 2)``.
        :return: A ``(..., len(row_offset_components))`` tensor of multipliers on those components' offsets (for
         :func:`get_combo_offsets`): the group's adaptive multiple, times what the predictors multiply the offset by.
         None if ``offset_state`` is None.
        """
        if offset_state is None:
            return None
        multipliers = []
        for c in self.row_offset_components:
            parts = []
            if getattr(c, 'adaptive_offset', None) is not None:
                parts.append(c.adaptive_offset.get_multiplier(offset_state[c.qualified_id]))
            if getattr(c, 'offset_predictors', None):
                parts.append(offset_state[self.PREDICTED_OFFSET_KEY.format(c.qualified_id)][..., 0].exp())
            multipliers.append(parts[0] if len(parts) == 1 else parts[0] * parts[1])
        return torch.stack(torch.broadcast_tensors(*multipliers), -1)

    def update_offset_state(self,
                            offset_state: dict[str, torch.Tensor],
                            input: torch.Tensor,
                            measured_mean: torch.Tensor,
                            combo_post: torch.Tensor,
                            measures: Sequence[str]) -> dict[str, torch.Tensor]:
        """
        One step of each adaptive component's per-group running average, after the update-step. Each group's reading
        is its residual from the standard regime's (predicted) measured-mean, as a multiple of the component's global
        offset; it counts in proportion to the posterior probability that the observation came from this component.
        With ``offset_predictors``, the reading is a multiple of the offset the predictors give for this timestep, so
        the running average holds what they leave unexplained.

        :param offset_state: The state before this step.
        :param input: The ``(num_groups, num_measures)`` observations (nan where unobserved).
        :param measured_mean: The ``(num_groups, num_measures)`` measured-mean of the predicted state (the standard
         regime's).
        :param combo_post: The ``(num_groups, num_combos)`` posterior combo-probabilities from the update-step.
        :param measures: The model's measures (the columns of ``input``).
        :return: The new state.
        """
        out = dict(offset_state)
        for component in self.adaptive_components:
            midx = measures.index(component.measure)
            k = self.mixture_measures.index(component.measure)
            in_regime = torch.as_tensor(
                [float(combo[k] is component) for combo in self.core_combos],
                dtype=combo_post.dtype,
                device=combo_post.device
            )
            observed = ~torch.isnan(input[:, midx])
            weight = (combo_post @ self.repeat_per_class(in_regime)) * observed
            reading = (input[:, midx].nan_to_num() - measured_mean[:, midx]) / component.offset
            predicted = offset_state.get(self.PREDICTED_OFFSET_KEY.format(component.qualified_id))
            if predicted is not None:
                reading = reading / predicted[:, 0].exp()
            out[component.qualified_id] = component.adaptive_offset.update(
                offset_state[component.qualified_id], reading=reading, weight=weight
            )
        return out

    def get_standard_probs(self, combo_probs: torch.Tensor, measures: Sequence[str]) -> torch.Tensor:
        """
        The probability that each measure is in its standard regime.

        :param combo_probs: A ``(num_groups, num_combos)`` tensor of combo-probabilities.
        :param measures: The measures to return probabilities for.
        :return: A ``(num_groups, len(measures))`` tensor with the probability that each measure is in its standard
         regime (always 1 for measures without mixture components).
        """
        mask = torch.ones((self._num_core_combos, len(measures)), dtype=combo_probs.dtype, device=combo_probs.device)
        for j, measure in enumerate(measures):
            if measure in self.mixture_measures:
                k = self.mixture_measures.index(measure)
                mask[:, j] = torch.as_tensor([float(combo[k].is_standard) for combo in self.core_combos])
        return combo_probs @ self.repeat_per_class(mask)

    def prepare(self,
                kwargs: Mapping,
                init_combo_probs: Optional[torch.Tensor],
                num_groups: int,
                num_timesteps: int) -> tuple[torch.Tensor, Sequence[torch.Tensor], set[str]]:
        """
        For a model's ``forward()``: the combo-prior for the first timestep, and the base-rates for the combo-prior
        at each timestep (``base_probs[t]``; time-varying if any components have predictors).

        :param kwargs: The ``forward()`` kwargs, which may include the components' predictors.
        :param init_combo_probs: The ``combo_probs`` of ``forward()``'s ``initial_state``, if any (evolved one step by
         the transition, like the mean/cov of ``initial_state``).
        :return: ``(combo_prior, base_probs, used_keys)``, where ``used_keys`` are the kwargs used.
        """
        component_X, used_keys = self._get_component_X(kwargs)

        # base-probs, the long run probability that the transitioning func converges to (for a given set of predictors)
        # in the absence of new observations/updates:
        if component_X:
            base_probs = self.get_base_probs(component_X).unbind(1)
            if len(base_probs) < num_timesteps:
                raise ValueError(
                    f"The mixture components' predictors have {len(base_probs)} timesteps, but expected (at least) "
                    f"{num_timesteps}."
                )
        else:
            base_probs = [self.get_base_probs()] * num_timesteps

        # combo-prior: for the most common case of a fresh run, it's just passing base-probs to the transition-func's
        # ``initial()`` method (within each class, with latent classes; and in the most common case that's just
        # returning base_probs).
        # so in most cases, the prior == base_probs.
        if init_combo_probs is None:
            combo_prior = self._initial_combo_probs(base_probs[0], num_groups)
        else:
            # alternate case: init_combo_probs was passed as part of initial state. like the mean/cov of
            # ``initial_state``, we treat as the state *before* the first timestep, so they're evolved one step by the
            # transition.
            combo_prior = self.get_next_prior(init_combo_probs.expand(num_groups, -1), base_probs[0])

        return combo_prior, base_probs, used_keys

    def _get_component_X(self, kwargs: Mapping) -> tuple[dict[str, torch.Tensor], set[str]]:
        """
        Pick out the predictors of components' base-rates from the model's ``forward()`` kwargs.

        :param kwargs: The keyword-arguments.
        :return: A tuple of (1) a dictionary mapping the ``qualified_id`` of each component with predictors to its
         ``(num_groups, num_timesteps, num_predictors)`` tensor, and (2) the keys used.
        """
        out, used = {}, set()
        for component in self.components:
            if not component.predictors:
                continue
            name = component.model_mat_kwarg_name
            key = f'{component.id}__{name}'
            if key not in kwargs:
                key = name
            if key not in kwargs:
                raise TypeError(
                    f"MixtureComponent '{component.id}' has predictors, so expected a `{name}` (or "
                    f"`{component.id}__{name}`) keyword-argument."
                )
            X = kwargs[key]
            if X.ndim != 3 or X.shape[-1] != len(component.predictors):
                raise ValueError(
                    f"Expected `{key}` to have shape (num_groups, num_timesteps, {len(component.predictors)}) for "
                    f"MixtureComponent '{component.id}', got {tuple(X.shape)}."
                )
            out[component.qualified_id] = X
            used.add(key)
        return out, used

    # latent-classes -------------------------------:
    @property
    def has_classes(self) -> bool:
        return self.num_classes > 1

    @property
    def _num_core_combos(self) -> int:
        """
        The number of combos of one regime per measure, i.e. within each latent class (``num_combos`` without classes).
        """
        return len(self.core_combos)

    @property
    def _class_log_prior(self) -> torch.Tensor:
        """
        :return: A ``(num_classes,)`` tensor: the log prior probability of each latent class (with classes), i.e. the
         learned share of groups in each class, before seeing any of their data. Compare
         ``Predictions.latent_class_probs``, each group's posterior.
        """
        all_prior_logits = torch.cat([torch.zeros_like(self._class_prior_logits[:1]), self._class_prior_logits])
        return torch.log_softmax(all_prior_logits, 0)

    def _expand_regime_logits_for_classes(self,
                                          regime_names: Sequence[str],
                                          regime_logits: Sequence[torch.Tensor]) -> Sequence[torch.Tensor]:
        # the class regime logits param can't be for every class b/c that's overparameterized, they're in reference to
        # the first class, we add that class's implicit zero here:
        class_regime_offsets = torch.cat(
            tensors=[torch.zeros_like(self._class_regime_offsets[:, :1]), self._class_regime_offsets],
            dim=1
        )
        # then map each regime to how the classes offset it:
        regime2class_offsets = dict(zip([c.qualified_id for c in self.components], class_regime_offsets.unbind(0)))
        # except for the standard regime, so we add that here:
        _zero = class_regime_offsets.new_zeros(self.num_classes)
        regime2class_offsets.update({r.qualified_id: _zero for r in self.standard_regimes})

        # expand each regime's logit from (...) to (..., num_classes); stacking them afterwards gives
        # (..., num_classes, num_regimes):
        regime_logits = [
            logit.unsqueeze(-1) + regime2class_offsets[nm]
            for nm, logit in zip(regime_names, regime_logits)
        ]
        return regime_logits

    def _split_classes(self, probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Given each ``comboXclass`` probability, split into (1) the probability of each class, (2) the probability of
        each combo *given* its class.

        :param probs: A ``(num_groups, num_combos)`` tensor of combo-probabilities.
        :return: Two items: (1) the ``(num_groups, num_classes, 1)`` probability of each class; (2) the
         ``(num_groups * num_classes, num_core_combos)`` probabilities of the combos given each class (the classes
         folded into the rows, so a transition sees them as more groups).
        """
        by_class = self._by_class(probs)
        class_mass = by_class.sum(-1, keepdim=True)
        # (the floor: a group can be (numerically) certain of its class, e.g. after many observations, so the other
        # classes' masses underflow. The derivatives of the division involve the mass squared and cubed, so the floor
        # must be large enough for those to be representable in float32 -- otherwise the gradient survives but the
        # hessian is nan, e.g. for `newton_refine()`. Below the floor, a class's within-probabilities sum to less than
        # one, but they're multiplied by its (even smaller) mass in `_merge_classes`.)
        per_class_probs = (by_class / class_mass.clamp_min(_CLASS_MASS_FLOOR)).flatten(0, 1)
        return class_mass, per_class_probs

    @staticmethod
    def _merge_classes(class_mass: torch.Tensor, within: torch.Tensor) -> torch.Tensor:
        """
        The inverse of ``_split_classes()``: back to a ``(num_groups, num_combos)`` tensor.
        """
        return (class_mass * within.unflatten(0, class_mass.shape[:2])).flatten(-2)

    @staticmethod
    def _validate_latent_classes(classes: Optional[Sequence[LatentClass]], component_ids: Sequence[str]):
        if not classes:
            return

        if len(classes) < 2:
            raise ValueError("`classes` needs at least two classes (or None, for no classes).")

        class_ids = [c.id for c in classes]

        if len(class_ids) != len(set(class_ids)):
            raise ValueError(f"Latent classes must have unique ids, got {class_ids}")

        if classes[0].relative_rate_init:
            raise ValueError(
                f"LatentClass '{class_ids[0]}' is the first (reference) class, so can't have `relative_rate_init`: the "
                f"other classes' rates are relative to its."
            )

        for cls in classes[1:]:
            if not any(ratio != 1 for ratio in cls.relative_rate_init.values()):
                raise ValueError(
                    f"LatentClass '{cls.id}' needs a `relative_rate_init` with at least one ratio other than 1 (vs. "
                    f"the reference class '{class_ids[0]}'); otherwise the classes start out identical."
                )
            unknown = set(cls.relative_rate_init) - set(component_ids)
            if unknown:
                raise ValueError(
                    f"LatentClass '{cls.id}': `relative_rate_init` has unknown components {sorted(unknown)}; expected "
                    f"(a subset of) {component_ids}"
                )

    @staticmethod
    def _init_latent_class_attrs(
            classes: Optional[Sequence[LatentClass]],
            component_ids: Sequence[str]
    ) -> tuple[Optional[torch.nn.Parameter], Optional[torch.nn.Parameter]]:
        if not classes:
            return None, None

        membership = [c.membership_prob_init for c in classes]
        if any(p is None for p in membership) and not all(p is None for p in membership):
            raise ValueError("`membership_prob_init` should be given for all classes, or for none.")

        # the prior logit of classes 1, ..., K-1 (class 0's is fixed at 0):
        log_membership = torch.zeros(len(classes), dtype=torch.get_default_dtype())
        if membership[0] is not None:
            log_membership = torch.as_tensor(membership, dtype=torch.get_default_dtype()).log()
        class_prior_logits = torch.nn.Parameter(log_membership[1:] - log_membership[0])

        # for each component (in the order of self.components), the offset to its logit in classes 1, ..., K-1 (class
        # 0's is fixed at 0): the log of the ratio of its odds (vs. its measure's standard regime) to class 0's.
        offsets = torch.zeros(len(component_ids), len(classes) - 1, dtype=torch.get_default_dtype())
        # (components a class doesn't list keep 0: a ratio of 1, i.e. the same rate as the reference class.)
        for k, latent_cls in enumerate(classes[1:]):
            for qualified_id, ratio in latent_cls.relative_rate_init.items():
                offsets[component_ids.index(qualified_id), k] = math.log(ratio)
        class_offsets = torch.nn.Parameter(offsets)

        return class_prior_logits, class_offsets

    def _get_class_probs(self, combo_probs: torch.Tensor) -> torch.Tensor:
        """
        The combo-probabilities are joint probabilities of (the regimes, the class), so a class's probability is the
        sum over the combos in that class. E.g. with classes ``a`` and ``b`` and one mixture measure, the combos are
        ``[(std, a), (low, a), (std, b), (low, b)]``, and ``P(a) = P(std, a) + P(low, a)``. See
        ``Predictions.latent_class_probs``.

        :param combo_probs: A ``(..., num_combos)`` tensor of combo-probabilities.
        :return: A ``(..., num_classes)`` tensor: the probability of each latent class.
        """
        return self._by_class(combo_probs).sum(-1)

    def _by_class(self, probs: torch.Tensor) -> torch.Tensor:
        """
        Reshape ``probs`` from a class-major ``(..., num_combos)`` tensor (with ``num_combos =
        num_core_combos * num_classes``) into a ``(..., num_classes, num_core_combos)`` tensor.

        :param probs: A ``(..., num_combos)`` tensor; ``num_combos`` is class-major (the first ``num_core_combos``
         combos are in the first class, and so on).
        :return: A ``(..., num_classes, num_core_combos)`` view.
        """
        return probs.unflatten(-1, (self.num_classes, self._num_core_combos))

    def repeat_per_class(self, x: torch.Tensor) -> torch.Tensor:
        """
        For things computed per core-combo that don't depend on the class (e.g. a combo's offsets): repeat them for
        each class, class-major.

        :param x: A ``(num_core_combos, ...)`` tensor.
        :return: A ``(num_combos, ...)`` tensor.
        """
        return x.repeat(self.num_classes, *[1] * (x.ndim - 1))
