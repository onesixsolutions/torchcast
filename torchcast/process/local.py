import torch
from typing import Optional, Union

from .process import Process
from .utils import StateElement, standardize_decay


class LocalLevel(Process):
    """
    Models a level that wanders over time, as a random walk. This is the simplest way to let a series' mean change.

    :param id: A unique identifier for this process.
    :param measure: The name of the measure this process belongs to. Can be omitted if the model has one measure.
    :param decay: Makes the level decay towards zero as we forecast further out. In that case you should center
     your series, or add another process that doesn't decay. Pass a float between 0 and 1 to fix the decay, or a pair
     of floats to learn it between those bounds. ``True`` learns it between .95 and 1, i.e. a half-life of at least
     ~13.5 timesteps. We encourage setting the bounds from your domain-knowledge. Values below .5 (or even .9) are
     often too rapid, and can cause vanishing gradients. Default None (no decay).
    """

    def __init__(self,
                 id: str,
                 measure: Optional[str] = None,
                 decay: Optional[Union[torch.nn.Module, tuple[float, float], float]] = None):
        super().__init__(
            id=id,
            state_elements=[StateElement(name='level', measure_multi=1.0, has_process_variance=True)],
            measure=measure
        )

        decay = standardize_decay(decay)
        self._has_decay = not isinstance(decay, float) or decay < 1.0
        self.state_elements['level'].set_transition_to(self.state_elements['level'], multi=decay)

    @property
    def intercept_state_element(self) -> Optional[str]:
        return None if self._has_decay else 'level'


class LocalTrend(Process):
    """
    Models a level with a velocity (slope) that also wanders over time, so forecasts can continue a trend.

    :param id: A unique identifier for this process.
    :param measure: The name of the measure this process belongs to. Can be omitted if the model has one measure.
    :param decay_velocity: Makes the velocity decay to zero as we forecast further out, so the trend flattens. By
     default it's learned between .95 (moderate decay) and 1.00 (no decay). Pass None for no decay.
    :param decay_position: Makes the position decay, like ``decay`` in :class:`LocalLevel`. Default is no decay.
    """
    _velocity_multi = 0.1  # trend has large effect on the prediction -- large values can lead to exploding predictions

    def __init__(self,
                 id: str,
                 measure: Optional[str] = None,
                 decay_velocity: Optional[Union[torch.nn.Module, tuple[float, float]]] = (0.95, 1.00),
                 decay_position: Optional[Union[torch.nn.Module, tuple[float, float]]] = None):
        # observed, transitions to itself (but with possible decay):
        position = StateElement(name='position', measure_multi=1.0, has_process_variance=True)
        decay_position = standardize_decay(decay_position)
        self._has_position_decay = not isinstance(decay_position, float) or decay_position < 1.0
        position.set_transition_to(position, multi=decay_position)

        # unobserved, transitions not only to itself but into position:
        velocity = StateElement(name='velocity', measure_multi=0.0, has_process_variance=True)
        decay_velocity = standardize_decay(decay_velocity)
        velocity.set_transition_to(velocity, multi=decay_velocity)
        velocity.set_transition_to(position, multi=self._velocity_multi)

        super().__init__(id=id, state_elements=[position, velocity], measure=measure)

    @property
    def intercept_state_element(self) -> Optional[str]:
        return None if self._has_position_decay else 'position'
