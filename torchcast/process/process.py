import numpy as np
from typing import Sequence, Optional

import torch

from .utils import StateElement, ProcessKwarg


class Process(torch.nn.Module):
    """
    The base class for processes, the building blocks of a model's latent state. Subclass it to write your own.

    A process is defined by its state-elements. From them, it builds its part of the model's measurement matrix
    (how the state shows up in the measure) and of its transition matrix (how the state evolves).

    :param id: A unique identifier for the process.
    :param state_elements: The process's ``StateElement`` objects.
    :param measure: The name of the measure this process belongs to. Can be omitted if the model has one measure.
    """

    linear_measurement = True
    linear_transition = True

    def __init__(self,
                 id: str,
                 state_elements: Sequence[StateElement],
                 measure: Optional[str] = None):
        super().__init__()

        self.id = id
        self.state_elements = torch.nn.ModuleDict()
        for state_element in state_elements:
            if state_element.name in self.state_elements:
                raise ValueError(f"duplicate state-element name: {state_element.name} in process {id}")
            self.state_elements[state_element.name] = state_element
        self._measure = measure
        self._device = None

        self.initial_mean = torch.nn.Parameter(torch.randn(self.rank) * 0.1)

    def get_initial_mean(self, start_offsets: Optional[Sequence]) -> torch.Tensor:
        return self.initial_mean

    @property
    def dt_unit(self) -> Optional[np.timedelta64]:
        return None

    @property
    def intercept_state_element(self) -> Optional[str]:
        return None

    @torch.no_grad()
    def update_intercept(self, value: torch.Tensor):
        if self.intercept_state_element:
            idx = next(i for i, s in enumerate(self.state_elements.values()) if s.name == self.intercept_state_element)
            self.initial_mean[idx] = value
        else:
            raise ValueError(f"{self.id} has no intercept state element to update")

    @property
    def has_measure(self) -> bool:
        return self._measure is not None

    @property
    def measure(self) -> str:
        if self._measure is None:
            raise ValueError(f"tried to access `measure` before it was set (process: {self.id})")
        return self._measure

    @measure.setter
    def measure(self, value: str):
        if self._measure is not None and self._measure != value:
            raise ValueError(f"tried to set `measure` on process {self.id} after it was already set")
        self._measure = value

    @property
    def measurement_kwargs(self) -> Sequence[ProcessKwarg]:
        """
        The keyword-arguments this process needs from the model's ``forward()``, as ``ProcessKwarg`` objects. The
        model passes them to ``get_measurement_matrix()``, or to ``prepare_measurement_cache()`` for a nonlinear
        process.
        """
        return []

    @property
    def rank(self) -> int:
        return len(self.state_elements)

    # measurement ----
    def get_measurement_matrix(self, **kwargs) -> torch.Tensor:
        if kwargs:
            raise ValueError(f"{self.id} received unexpected kwargs: {set(kwargs)}")
        if not self.linear_measurement:
            raise TypeError(f"This method should never be called because {self.id} has nonlinear measure-fun.")
        out = [state_element.measure_multi() for state_element in self.state_elements.values()]
        return torch.stack(out, dim=0)

    def prepare_measurement_cache(self, **kwargs) -> dict:
        """
        Lets a nonlinear process do its per-forward-pass setup once, rather than at every timestep. The returned
        dict is passed to ``get_measured_mean()`` and ``get_measurement_jacobian()``.

        A linear process builds its measurement matrix for all groups and times at the outset. A nonlinear process
        can't, because its measured-mean and jacobian depend on the state-mean at each timestep. But some of the work
        can still be done up front. For example, :class:`.SaturatedLinearModel` validates its model-matrix and splits
        it into a list with one tensor per timestep, which is cheap to index into.
        """
        raise NotImplementedError

    def get_measured_mean(self, mean: torch.Tensor, time: Optional[int], cache: dict) -> torch.Tensor:
        """
        Applies a nonlinear process's measurement function to the state-mean.

        :param mean: The state-mean at the given time.
        :param time: The current time-step, used to index into the cache. Must also support ``time=None``, for when
         ``mean`` covers all times, e.g. a flattened ``(num_groups * num_timesteps, ...)`` tensor.
        :param cache: A dictionary returned by ``prepare_measurement_cache()``.
        """
        raise NotImplementedError

    def get_measurement_jacobian(self, mean: torch.Tensor, time: Optional[int], cache: dict) -> torch.Tensor:
        """
        Computes the jacobian of a nonlinear process's measurement function at the state-mean. This is the
        linearization the extended kalman filter uses.

        :param mean: The state-mean at the given time.
        :param time: The current time-step, used to index into the cache. Must also support ``time=None``, for when
         ``mean`` covers all times, e.g. a flattened ``(num_groups * num_timesteps, ...)`` tensor.
        :param cache: A dictionary returned by ``prepare_measurement_cache()``.
        """
        raise NotImplementedError

    # transitions ----
    def get_transition_matrix(self) -> torch.Tensor:
        if not self.linear_transition:
            raise TypeError(f"This method should never be called because {self.id} has nonlinear transition-fun.")

        name_to_idx = {name: i for i, name in enumerate(self.state_elements)}

        # with autograd we can't modify in-place, so first need a data-structure to hold possible multiple values as
        # a list...
        transition_sums = {}
        for state_element in self.state_elements.values():
            from_idx = name_to_idx[state_element.name]
            for to_name, multi in state_element.transitions_to.items():
                to_idx = name_to_idx[to_name]
                key = (to_idx, from_idx)
                if key not in transition_sums:
                    transition_sums[key] = []
                transition_sums[key].append(multi())

        # ...then on the second loop, we sum each list for a single element:
        out = torch.zeros((self.rank, self.rank), device=self.initial_mean.device)
        for (from_idx, to_idx), multis in transition_sums.items():
            out[from_idx, to_idx] = sum(multis)
        return out

    def __repr__(self) -> str:
        return f'{type(self).__name__}(id={repr(self.id)}, measure={repr(self._measure)})'
