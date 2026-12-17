"""
Mixture-of-regimes support for state-space models.

A measure can have one or more :class:`MixtureComponent` alternatives to its standard measurement model. Each
component is an *offset* from the standard regime. In the component's regime, an observation is the usual
(state-dependent) measured-mean plus the component's learned offset, and the component's learned variance is added to
the measurement-noise. This is particularly useful for rare outliers with a clear data-generating process. For
example, customers might usually have long visits but occasionally very short ones. It helps most when you forecast
on a transformed scale, where such outliers cause trouble in the back-transform: if visit durations were log1p
transformed, an outlier would increase the variance, and so lead to implausibly large back-transformed forecasts.

The :class:`MixtureModel` owns the components. For multiple measures, it enumerates the possible "combos" of regimes,
e.g. ``[(measure1=standard, measure2=standard), (measure1=weird, measure2=standard), ...]``. Regime probabilities are
tracked jointly over this table, so p(measure_x=weird) can vary over time and across groups.

Optionally, groups can belong to latent classes (``MixtureModel(..., classes=[LatentClass(...), ...])``), each with its
own base-rates for the components. This is a discrete random effect on the base-rates, e.g. some customers have outliers
much more often than others. The table of combos is then repeated once per class. A group never changes class, so its
posterior over classes accumulates evidence over all of its timesteps, and carries over into forecasts.
"""
from .regime_transition import RegimeTransition, StaticTransition, StickyTransition
from .component import MixtureComponent, StandardRegime, STANDARD_REGIME_ID
from .latent_class import LatentClass
from .model import MixtureModel