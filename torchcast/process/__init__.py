"""
You build a model's latent state from ``Process`` modules. Each one describes a part of the state underlying your
time-series, and how it evolves over time:

* :class:`.LocalLevel` - a random walk.
* :class:`.LocalTrend` - a random walk with an (optionally damped) velocity.
* :class:`.Season` - seasonal structure, using the fourier-series based model from
  `De Livera, A.M., Hyndman, R.J., & Snyder, R. D. (2011)`.
* :class:`.LinearModel` - a linear model of external predictors.
* :class:`.SaturatedLinearModel` - a linear model whose effect saturates at a ceiling (via the EKF).

----------
"""

from .process import Process
from .regression import LinearModel, SaturatedLinearModel
from .local import LocalLevel, LocalTrend
from .season import Season
