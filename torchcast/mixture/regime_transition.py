import torch


class RegimeTransition(torch.nn.Module):
    """
    The base class for how the probability of each regime-combo evolves over time. Subclass it to write your own,
    and pass it to :class:`MixtureModel` as ``transition``.

    Subclasses implement :func:`initial`, the combo-prior at the first timestep, and :func:`forward`, the combo-prior
    at the next timestep given the combo-posterior at the current one. Both receive ``base_probs``, the long-run
    probability of each combo implied by the components' base-rates. It's a ``(num_combos,)`` tensor, or
    ``(num_groups, num_combos)`` if any components have predictors (then it's for the timestep the prior is for).

    With latent classes (``MixtureModel(classes=...)``), a transition only sees the combos within one class, so
    ``num_combos`` is the number per class. The :class:`MixtureModel` treats each class of each group as a separate
    group, passing the combo-probabilities given the class and that class's base-rates. It then scales the result by
    the probability of the class. So groups never change class, and the classes share the transition's parameters.
    """

    def __init__(self, num_combos: int):
        super().__init__()
        self.num_combos = num_combos

    def initial(self, base_probs: torch.Tensor, num_groups: int) -> torch.Tensor:
        """
        Returns the combo-prior at the first timestep. By default, that's ``base_probs``.

        :param base_probs: A ``(num_combos,)`` or ``(num_groups, num_combos)`` tensor.
        :param num_groups: The number of groups.
        :return: A ``(num_groups, num_combos)`` tensor of combo-probabilities.
        """
        return base_probs.expand(num_groups, -1)

    def forward(self, posterior: torch.Tensor, base_probs: torch.Tensor) -> torch.Tensor:
        """
        Returns the combo-prior at the next timestep, given the combo-posterior at the current one.

        :param posterior: A ``(num_groups, num_combos)`` tensor of combo-probabilities at the current timestep.
        :param base_probs: A ``(num_combos,)`` or ``(num_groups, num_combos)`` tensor, for the next timestep.
        :return: A ``(num_groups, num_combos)`` tensor of combo-probabilities at the next timestep.
        """
        raise NotImplementedError



class StaticTransition(RegimeTransition):
    """
    A transition with regimes that are independent across timesteps, so the regime-prior at every timestep is
    ``base_probs``, whatever the previous posterior was. It has no parameters.

    With latent classes (``MixtureModel(classes=...)``), the regimes are independent across timesteps given the
    class. A group's class stays fixed, so its base-rates are a mixture over the classes, learned from all of its
    timesteps.

    :param num_combos: The number of regime-combos.
    """

    def forward(self, posterior: torch.Tensor, base_probs: torch.Tensor) -> torch.Tensor:
        return base_probs.expand(posterior.shape[0], -1)


class StickyTransition(RegimeTransition):
    """
    A transition whose regimes persist over time, e.g. a group in an outlier regime is likely to stay in it at the next
    timestep. This is the default transition.

    Each regime-combo ``i`` persists with a learned probability ``stay_i``. Otherwise, the next combo is drawn from a
    shared distribution ``b``. We don't learn ``b`` directly. Instead, it's set to ``b ∝ base_probs * (1 - stay)``,
    which makes ``base_probs`` the stationary distribution of the transition. That way ``base_probs`` keeps its
    meaning as the long-run probability of each combo. It's also the initial distribution. With ``stay = 0``, this is
    the same as :class:`StaticTransition`. If components have predictors, the base-rates vary over time, and
    ``base_probs`` is the stationary distribution for the current predictors.

    :param num_combos: The number of regime-combos.
    :param stay_init: The initial probability of persisting in the current combo.
    """

    def __init__(self, num_combos: int, stay_init: float = 0.1):
        super().__init__(num_combos=num_combos)
        assert 0 < stay_init < 1
        stay_init = torch.as_tensor(stay_init, dtype=torch.get_default_dtype())
        self._stay_logit = torch.nn.Parameter(
            (torch.log(stay_init) - torch.log1p(-stay_init)).expand(num_combos).clone()
        )

    def get_stay_prob(self) -> torch.Tensor:
        """
        Returns ``stay``, the probability of persisting in each combo, as a ``(num_combos,)`` tensor.
        """
        return torch.sigmoid(self._stay_logit)

    def _jump_probs(self, base_probs: torch.Tensor) -> torch.Tensor:
        b = base_probs * (1 - self.get_stay_prob())
        return b / b.sum(-1, keepdim=True)

    def forward(self, posterior: torch.Tensor, base_probs: torch.Tensor) -> torch.Tensor:
        stay = self.get_stay_prob()
        # equivalent to `posterior @ self.get_matrix(base_probs)`, without materializing the matrix:
        leave = (posterior * (1 - stay)).sum(-1, keepdim=True)
        # for an explanation of why only ``_jump_probs`` takes ``base_probs`` and ``stay`` doesn't, see this
        # class's main docstring
        return posterior * stay + leave * self._jump_probs(base_probs)

    def get_matrix(self, base_probs: torch.Tensor) -> torch.Tensor:
        """
        Builds the transition-matrix, for inspection and testing. (``forward()`` applies it without building it.)

        :param base_probs: A ``(num_combos,)`` tensor. Components with predictors have base-rates that vary by group,
         so this doesn't support them.
        :return: The ``(num_combos, num_combos)`` transition-matrix.
        """
        stay = self.get_stay_prob()
        return torch.diag(stay) + (1 - stay).unsqueeze(-1) * self._jump_probs(base_probs).unsqueeze(0)
