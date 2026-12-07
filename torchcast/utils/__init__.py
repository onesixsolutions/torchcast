"""
Utilities for getting data into and out of torchcast models, and for training them:

* Data-utils that turn a pandas DataFrame into a :class:`.TimeSeriesDataset` or :class:`.TimeSeriesDataLoader`, and
  :func:`.complete_times`, which makes implicit missing data explicit.
* :func:`.add_season_features`, which adds fourier-series features of the time, for use as seasonal predictors.
* :func:`.make_baseline`, a simple baseline forecast to compare more sophisticated models against.
* Simple trainers for PyTorch models, including torchcast's models when the data are too big for ``fit()``, and
  trainers for networks that embed complex seasonal patterns into a few dimensions.
* :class:`.Stopping`, which decides when a state-space model's ``fit()`` has converged.
"""

from .features import add_season_features
from .data import TimeSeriesDataset, TimeSeriesDataLoader, complete_times
from .baseline import make_baseline
from .training import SimpleTrainer, StateSpaceTrainer, ModelMatEmbeddingsTrainer, SeasonalEmbeddingsTrainer
from .stopping import Stopping
