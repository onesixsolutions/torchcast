import itertools
import math
from typing import Sequence, Optional, Mapping, Union

import torch

from torchcast.mixture import LatentClass, MixtureComponent, StandardRegime, StickyTransition
from torchcast.mixture.regime_transition import RegimeTransition

RegimeType = Union[StandardRegime, MixtureComponent]

# a floor on a latent class's probability-mass, when dividing by it (see ``MixtureModel._split_classes``): its cube is
# still representable in float32 (whose smallest normal is ~1e-38)
_CLASS_MASS_FLOOR = 1e-12


class MixtureModel(torch.nn.Module):
    """
    Experimental. Adds mixture components to a state-space model, so that some observations can come from an
    alternative regime (e.g. outliers) instead of moving the state. Pass it as the ``mixture`` argument of
    :class:`.KalmanFilter` or :class:`.BinomialFilter`.

    It owns the :class:`MixtureComponent` objects, the :class:`RegimeTransition`, and a fixed table of
    regime-combos. A combo has one entry per mixture measure, in the order of ``self.mixture_measures``. Each entry is
    one of that measure's regimes (see :func:`get_regimes`), meaning its :class:`.StandardRegime` or one of its
    components. Measures without components are always in the standard regime, so they aren't in the table. The first
    combo is always all-standard.

    :param components: The mixture components. Mixture measures are ordered by their first appearance here.
    :param transition: A :class:`RegimeTransition`, controlling how combo-probabilities evolve over time. Defaults to
     :class:`StickyTransition`.
    :param joseph_form: Whether the update-step for the non-standard regime-combos uses the Joseph form of the
     covariance update. (The all-standard combo follows the model's ``joseph_form``.) With mixtures, the update runs
     once per regime-combo, and the Joseph form's intermediate results, kept for the backward pass, can dominate
     memory during training. ``False`` uses the simpler ``P - K @ H @ P``, which needs less memory and compute but is
     less numerically robust. The non-standard combos are the safer place for that trade: a component's extra
     variance makes their update better-conditioned, and their covariances only matter in proportion to their
     posterior probability. Default True.
    :param classes: Optional :class:`LatentClass` objects (at least two), which let groups differ in how often each
     component occurs. This is a discrete random effect on the base-rates. With ``K`` classes, the table of combos is
     ``core_combos`` repeated once per class, class-major: the first ``len(core_combos)`` combos are in the first
     class, and so on. (Each of ``self.labels`` ends with the class's id.) Each component's logit gets a learned
     per-class offset, and each class gets a learned prior logit. Both are fixed at 0 for the first class, so the
     model is identified. The classes share the ``transition``, which is applied within each class (see
     :class:`RegimeTransition`), and groups never change class. The extra cost of classes is small: combos with the
     same observed regimes share a state-update and likelihood (see :func:`get_effective_combos`), so only the
     bookkeeping of combo-probabilities grows with ``K``. Use ``Predictions.latent_class_probs`` for each group's
     posterior probability of each class. Default None (no classes).
    """

    def __init__(self,
                 components: Sequence[MixtureComponent],
                 transition: Optional[RegimeTransition] = None,
                 joseph_form: bool = True,
                 classes: Optional[Sequence[LatentClass]] = None):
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

    def get_next_prior(self, posterior: torch.Tensor, base_probs: torch.Tensor) -> torch.Tensor:
        """
        Applies ``self.transition`` to the combo-posterior, to get the combo-prior at the next timestep. With latent
        classes, the transition applies within each class (see :class:`RegimeTransition`), so the probability of each
        class doesn't change.

        :param posterior: A ``(num_groups, num_combos)`` tensor of combo-probabilities at the current timestep.
        :param base_probs: A ``(num_combos,)`` or ``(num_groups, num_combos)`` tensor, for the next timestep.
        :return: A ``(num_groups, num_combos)`` tensor of combo-probabilities at the next timestep.
        """
        if not self.has_classes:
            return self.transition(posterior, base_probs)
        class_mass, within = self._split_classes(posterior)
        _, within_base = self._split_classes(base_probs.expand_as(posterior))
        return self._merge_classes(class_mass, self.transition(within, within_base))

    def _initial_combo_probs(self, base_probs: torch.Tensor, num_groups: int) -> torch.Tensor:
        """
        Gets the combo-prior at the first timestep from the transition's ``initial()``, applied within each class if
        there are latent classes.
        """
        if not self.has_classes:
            return self.transition.initial(base_probs, num_groups)
        class_mass, within_base = self._split_classes(base_probs.expand(num_groups, -1))
        return self._merge_classes(class_mass, self.transition.initial(within_base, num_groups * self.num_classes))

    def validate(self, measures: Sequence[str], non_gaussian_measures: Sequence[str] = ()) -> None:
        """
        Checks that the mixture fits the model: each mixture measure must be one of the model's measures, with a
        gaussian likelihood. The :class:`.StateSpaceModel` calls this.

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
        """The number of regime-combos, which is ``len(core_combos)`` times the number of latent classes."""
        return self._num_core_combos * self.num_classes

    def get_regimes(self, measure: str) -> list[RegimeType]:
        """
        Returns a measure's regimes, starting with its :class:`.StandardRegime`, then its components.

        :param measure: A mixture measure.
        """
        k = self.mixture_measures.index(measure)
        return [self.standard_regimes[k]] + [c for c in self.components if c.measure == measure]

    def get_base_probs(self, component_X: Optional[Mapping[str, torch.Tensor]] = None) -> torch.Tensor:
        """
        Returns the long-run probability of each combo. See ``_get_log_base_probs()``.
        """
        return self._get_log_base_probs(component_X).exp()

    def _get_log_base_probs(self, component_X: Optional[Mapping[str, torch.Tensor]] = None) -> torch.Tensor:
        """
        Gets the long-run log-probability of each combo of regimes, e.g. ``(measure1='standard', measure2='weird')``.

        Regimes are independent across measures, so a combo's log-probability is the sum of its regimes'. Within a
        measure, the standard regime has logit 0 and each component has its own logit, which can depend on
        predictors. With latent classes, it's the log prior probability of the combo's class, plus the
        log-probability of its regimes given the class. Given the class, each component's logit has the class's
        offset added.

        :param component_X: Required if any components have predictors. It's the output of ``_get_component_X()``
         (keyed by ``qualified_id``), or slices of it (e.g. for one timestep), all with the same leading dims.
        :return: A ``(num_combos,)`` tensor, or ``(*leading_dims, num_combos)`` with predictors.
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
        Groups the combos that can't be told apart given the observed measures, so each group needs only one
        state-update and likelihood.

        When some measures are missing, combos that differ only in those measures imply the same likelihood and the
        same state-update. Each 'effective' combo (aka a hypothesis) stands for all the combos that are
        indistinguishable given ``measures``. The class doesn't affect the likelihood or the state-update either, so
        each class's combos map to the same effective combos.

        :param measures: The observed measures.
        :return: A tuple of two items. The first is a list of the unique effective combos. Each is a tuple with the
         ``qualified_id`` of each component in effect, i.e. one for each observed measure that's in a non-standard
         regime. The first is always the empty tuple (all-standard). The second item is a ``(num_combos,)`` long
         tensor, mapping each combo to its effective combo (an index into the first item).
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
                          like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Gets how an effective combo changes each measure's prediction: an offset to its measured-mean, and a
        variance to add to its measurement-noise. Both are zero for measures in the standard regime.

        :param components: The ``qualified_id`` of each component that's in effect.
        :param measures: The observed measures.
        :param like: A tensor whose dtype and device to use.
        :return: Two ``(num_measures,)`` tensors, the offsets and the extra variances.
        """
        zero = torch.zeros((), dtype=like.dtype, device=like.device)
        shift, extra_var = [zero] * len(measures), [zero] * len(measures)
        for qualified_id in components:
            component = self._components_by_id[qualified_id]
            midx = measures.index(component.measure)
            shift[midx], extra_var[midx] = component.offset, component.extra_var
        return torch.stack(shift), torch.stack(extra_var)

    def get_standard_probs(self, combo_probs: torch.Tensor, measures: Sequence[str]) -> torch.Tensor:
        """
        Returns the probability that each measure is in its standard regime. It's always 1 for measures without
        mixture components.

        :param combo_probs: A ``(num_groups, num_combos)`` tensor of combo-probabilities.
        :param measures: The measures to return probabilities for.
        :return: A ``(num_groups, len(measures))`` tensor.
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
        Sets up the regime-probabilities for a model's ``forward()``. It returns the combo-prior for the first
        timestep, and the base-rates for each timestep (``base_probs[t]``), which vary over time if any components
        have predictors.

        :param kwargs: The ``forward()`` kwargs, which may include the components' predictors.
        :param init_combo_probs: The ``combo_probs`` of ``forward()``'s ``initial_state``, if any. Like the mean and
         cov of ``initial_state``, they're for the time before the first timestep, so the transition evolves them one
         step.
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
        Picks out the predictors of components' base-rates from the model's ``forward()`` kwargs.

        :param kwargs: The keyword-arguments.
        :return: A tuple of two items. The first is a dictionary mapping the ``qualified_id`` of each component with
         predictors to its ``(num_groups, num_timesteps, num_predictors)`` tensor. The second is the keys used.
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
        The number of combos within each latent class (one regime per measure). Without classes, it's ``num_combos``.
        """
        return len(self.core_combos)

    @property
    def _class_log_prior(self) -> torch.Tensor:
        """
        The log prior probability of each latent class, as a ``(num_classes,)`` tensor. It's the learned share of
        groups in each class, before seeing any of their data. ``Predictions.latent_class_probs`` has each group's
        posterior.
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
        Splits the joint probability of each combo and class into the probability of each class, and the probability
        of each combo given its class. The second is laid out so that a transition sees each class as another group.

        :param probs: A ``(num_groups, num_combos)`` tensor of combo-probabilities.
        :return: Two items. The first is the ``(num_groups, num_classes, 1)`` probability of each class. The second
         is the ``(num_groups * num_classes, num_core_combos)`` probability of each combo given each class.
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
        Undoes ``_split_classes()``, returning a ``(num_groups, num_combos)`` tensor.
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
        Returns the probability of each latent class, as used by ``Predictions.latent_class_probs``.

        The combo-probabilities are joint probabilities of the regimes and the class, so a class's probability is the
        sum over its combos. For example, with classes ``a`` and ``b`` and one mixture measure, the combos are
        ``[(std, a), (low, a), (std, b), (low, b)]``, and ``P(a) = P(std, a) + P(low, a)``.

        :param combo_probs: A ``(..., num_combos)`` tensor of combo-probabilities.
        :return: A ``(..., num_classes)`` tensor.
        """
        return self._by_class(combo_probs).sum(-1)

    def _by_class(self, probs: torch.Tensor) -> torch.Tensor:
        """
        Reshapes combo-probabilities so that the class has its own dimension.

        :param probs: A ``(..., num_combos)`` tensor, class-major: the first ``num_core_combos`` combos are in the
         first class, and so on.
        :return: A ``(..., num_classes, num_core_combos)`` view.
        """
        return probs.unflatten(-1, (self.num_classes, self._num_core_combos))

    def repeat_per_class(self, x: torch.Tensor) -> torch.Tensor:
        """
        Repeats something computed per core-combo (e.g. a combo's offsets) for each class, class-major. Use it for
        things that don't depend on the class.

        :param x: A ``(num_core_combos, ...)`` tensor.
        :return: A ``(num_combos, ...)`` tensor.
        """
        return x.repeat(self.num_classes, *[1] * (x.ndim - 1))
