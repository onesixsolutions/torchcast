import torch


class ClassTransition(torch.nn.Module):
    """
    Base-class for how groups change latent class over time, for :class:`MixtureModel`'s ``class_transition``.
    Without one, a group's class is fixed: its posterior over classes accumulates evidence over all of its timesteps,
    so a group whose behavior changes (e.g. its outliers become much rarer) stays in the class that fit its past. With
    one, the class is a Markov chain, so old evidence fades and the posterior can follow the change.

    At each timestep, the model applies it before its (within-class) ``transition``. The regime carries over when the
    class changes: a group in a component's regime stays in it, and the ``transition`` then moves it toward the new
    class's base-rates.

    Subclasses implement :func:`get_matrix`, the ``(num_classes, num_classes)`` transition-matrix; it receives the
    model's learned class prior, e.g. to keep it stationary. They can also override :func:`forward` to apply the
    matrix without building it.

    :param num_classes: The number of latent classes (the length of the model's ``classes``).
    """

    def __init__(self, num_classes: int):
        super().__init__()
        if num_classes < 2:
            raise ValueError("`num_classes` must be at least 2.")
        self.num_classes = num_classes

    def get_matrix(self, class_log_prior: torch.Tensor) -> torch.Tensor:
        """
        :param class_log_prior: The ``(num_classes,)`` log prior probability of each class.
        :return: The ``(num_classes, num_classes)`` matrix: row ``c`` is the next class's distribution, from ``c``.
        """
        raise NotImplementedError

    def forward(self, by_class: torch.Tensor, class_log_prior: torch.Tensor) -> torch.Tensor:
        """
        :param by_class: A ``(num_groups, num_classes, num_core_combos)`` tensor of joint probabilities of each class
         and regime-combo.
        :param class_log_prior: The ``(num_classes,)`` log prior probability of each class.
        :return: The same after one step of the class-chain, with each regime carried over.
        """
        return torch.einsum('gcr,cd->gdr', by_class, self.get_matrix(class_log_prior))


class StickyClassTransition(ClassTransition):
    """
    A slow class-chain (see :class:`ClassTransition`), like :class:`StickyTransition` for the regimes. At each
    timestep, a group stays in class ``c`` with probability ``stay_c``. Otherwise it jumps to a class drawn in
    proportion to ``prior * (1 - stay)``, where ``prior`` is the model's learned prior over classes. That choice keeps
    the prior stationary: the share of groups in each class doesn't drift over time, so the prior keeps its meaning as
    the share of groups in each class. A jump can land back in the same class, so a group's expected time in class
    ``c`` is a bit more than ``1 / (1 - stay_c)`` timesteps: about 100 for a ``stay`` of .99.

    :param num_classes: The number of latent classes (the length of the model's ``classes``).
    :param stay_init: Initial value for the probability of staying in each class, at each timestep.
    :param min_stay: A floor on the probability of staying. Without it, a fit can make the classes switch so often
     that they act like extra regimes rather than lasting differences between groups. ``stay`` is then
     ``min_stay + (1 - min_stay) * sigmoid(logit)``. Default 0 (no floor).
    """

    def __init__(self, num_classes: int, stay_init: float = .99, min_stay: float = 0.):
        super().__init__(num_classes=num_classes)
        if not 0 <= min_stay < 1:
            raise ValueError("`min_stay` must be in [0, 1).")
        if not min_stay < stay_init < 1:
            raise ValueError("`stay_init` must be between `min_stay` and 1.")
        self.min_stay = min_stay
        p = torch.as_tensor((stay_init - min_stay) / (1 - min_stay), dtype=torch.get_default_dtype())
        self._stay_logit = torch.nn.Parameter((torch.log(p) - torch.log1p(-p)).expand(num_classes).clone())

    def get_stay_prob(self) -> torch.Tensor:
        """
        :return: A ``(num_classes,)`` tensor: the probability of staying in each class, at each timestep.
        """
        return self.min_stay + (1 - self.min_stay) * torch.sigmoid(self._stay_logit)

    def _jump_probs(self, class_log_prior: torch.Tensor) -> torch.Tensor:
        b = class_log_prior.exp() * (1 - self.get_stay_prob())
        # (the floor: if every class's stay rounds to 1, no mass leaves, and the jump-probabilities don't matter)
        return b / b.sum(-1, keepdim=True).clamp_min(torch.finfo(b.dtype).tiny)

    def forward(self, by_class: torch.Tensor, class_log_prior: torch.Tensor) -> torch.Tensor:
        stay = self.get_stay_prob().unsqueeze(-1)  # (num_classes, 1)
        # the mass leaving any class, per regime-combo (equivalent to ``einsum('gcr,cd->gdr', by_class, matrix)``):
        leave = (by_class * (1 - stay)).sum(-2, keepdim=True)  # (num_groups, 1, num_core_combos)
        return by_class * stay + leave * self._jump_probs(class_log_prior).unsqueeze(-1)

    def get_matrix(self, class_log_prior: torch.Tensor) -> torch.Tensor:
        # (``forward()`` applies it without building it)
        stay = self.get_stay_prob()
        return torch.diag(stay) + (1 - stay).unsqueeze(-1) * self._jump_probs(class_log_prior).unsqueeze(0)

    def extra_repr(self) -> str:
        return f'num_classes={self.num_classes}, min_stay={self.min_stay}'
