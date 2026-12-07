from typing import Mapping, Optional


class LatentClass:
    """
    A latent class of groups with its own base-rates for the mixture components, e.g. customers who have outliers
    much more often than others. Pass these to :class:`MixtureModel` as ``classes``.

    We don't know which class a group is in. The model learns each class's base-rates, and its posterior over each
    group's class accumulates evidence over all of the group's timesteps.

    The first of a model's classes is the reference class. Its base-rates are the components' own (see
    :class:`MixtureComponent`'s ``prob_init``). Each other class's base-rates are set relative to the reference's,
    with ``relative_rate_init``.

    :param id: A name for the class, unique among the model's classes.
    :param membership_prob_init: The initial prior probability that a group is in this class. Give it for all of the
     model's classes (they're normalized to sum to 1), or for none (equal probabilities).
    :param relative_rate_init: Each component's initial rate in this class, relative to the reference class. It's a
     dictionary keyed by the component's ``qualified_id`` (``'{measure}.{id}'``). For example,
     ``{'log_spend.high': .1}`` makes a 'high' regime about 10x less common. Strictly, the value multiplies the
     component's odds against its measure's standard regime, which for a rare component is about the same as its
     rate. Components that aren't listed start as in the reference class. It's required for every class after the
     first, with at least one value other than 1; otherwise the classes would start out identical.
    """

    def __init__(self,
                 id: str,
                 membership_prob_init: Optional[float] = None,
                 relative_rate_init: Optional[Mapping[str, float]] = None):
        self.id = id
        if membership_prob_init is not None and not 0 < membership_prob_init < 1:
            raise ValueError(f"LatentClass '{id}': `membership_prob_init` must be between 0 and 1.")
        self.membership_prob_init = membership_prob_init
        self.relative_rate_init = dict(relative_rate_init or {})
        for key, ratio in self.relative_rate_init.items():
            if not ratio > 0:
                raise ValueError(f"LatentClass '{id}': `relative_rate_init['{key}']` must be positive, got {ratio}.")

    def __repr__(self) -> str:
        return f'{type(self).__name__}(id={repr(self.id)})'
