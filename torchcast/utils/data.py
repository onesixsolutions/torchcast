import datetime
import itertools
import pandas as pd

from typing import Sequence, Any, Union, Optional, Tuple, Callable, TYPE_CHECKING
from warnings import warn

import numpy as np
import torch

from torch import Tensor
from torch.utils.data import TensorDataset, DataLoader, Dataset

from torchcast.internals.utils import ragged_cat, true1d_idx

if TYPE_CHECKING:
    from pandas import DataFrame
    from torchcast.state_space.transforms import Transform


class TimeSeriesDataset(TensorDataset):
    """
    A batch of time-series as ``(num_groups, num_timesteps, num_measures)`` tensors, together with what each
    dimension means. Usually you'd create one with :func:`TimeSeriesDataset.from_dataframe`.

    Along with the tensors, it keeps the name of each group (the first dimension), each group's start time and the
    time-unit (the second dimension), and the names of the measures (the third dimension). Unlike
    :class:`torch.utils.data.TensorDataset`, indexing a :class:`.TimeSeriesDataset` returns another
    :class:`.TimeSeriesDataset`, not a tuple of tensors. So to iterate over batches, use :class:`.TimeSeriesDataLoader`
    rather than a plain ``DataLoader``.
    """
    _repr_attrs = ('sizes', 'measures')

    def __init__(self,
                 *tensors: Tensor,
                 group_names: Sequence[Any],
                 start_times: Union[np.ndarray, Sequence],
                 measures: Sequence[Sequence[str]],
                 dt_unit: Optional[str]):

        if not isinstance(group_names, np.ndarray):
            group_names = np.array(group_names)

        assert len(group_names) == len(set(group_names))
        assert len(group_names) == len(start_times)
        assert len(tensors) == len(measures)

        for i, (tensor, tensor_measures) in enumerate(zip(tensors, measures)):
            if isinstance(tensor_measures, str):
                raise ValueError(f"Expected measures to be a list of lists/tuples, but element-{i} is a string.")
            if len(tensor.shape) < 3:
                raise ValueError(f"Tensor {i} has < 3 dimensions")
            if tensor.shape[0] != len(group_names):
                raise ValueError(f"Tensor {i}'s first dimension has length != {len(group_names)}.")
            if tensor.shape[2] != len(tensor_measures):
                raise ValueError(f"Tensor {i}'s 3rd dimension has length != len({tensor_measures}).")

        self.measures = tuple(tuple(m) for m in measures)

        self.group_names = group_names
        self.dt_unit = None
        if dt_unit:
            if not isinstance(dt_unit, np.timedelta64):
                dt_unit = np.timedelta64(1, dt_unit)
            self.dt_unit = dt_unit
        start_times = np.asanyarray(start_times)
        if self.dt_unit:
            assert len(start_times.shape) == 1
            if isinstance(start_times[0], (np.datetime64, datetime.datetime)):
                start_times = np.array(start_times, dtype='datetime64')
            else:
                raise ValueError("`dt_unit` is not None but `start_times` is not an array of datetimes")
        else:
            if not isinstance(start_times[0], int) and not float(start_times[0]).is_integer():
                raise ValueError(
                    f"`dt_unit` is None but `start_times` does not appear to be integers "
                    f"(e.g. start_times[0] is {start_times[0]})."
                )
        self.start_times = start_times
        super().__init__(*tensors)

    @property
    def all_measures(self) -> tuple:
        return tuple(itertools.chain.from_iterable(self.measures))

    def to(self, *args, **kwargs) -> 'TimeSeriesDataset':
        new_tensors = [x.to(*args, **kwargs) for x in self.tensors]
        return self.with_new_tensors(*new_tensors)

    def __repr__(self) -> str:
        kwargs = []
        for k in self._repr_attrs:
            v = getattr(self, k)
            if isinstance(v, Tensor):
                v = v.size()
            kwargs.append("{}={!r}".format(k, v))
        return "{}({})".format(type(self).__name__, ", ".join(kwargs))

    @torch.no_grad()
    def standardize(self,
                    dataset: Optional['TimeSeriesDataset'] = None,
                    which: Sequence[int] = (1,)) -> 'TimeSeriesDataset':
        """
        Standardizes tensors (subtracting the mean and dividing by the std-dev), using this dataset's mean and
        std-dev. To avoid leakage, you can standardize a validation set with the training set's statistics, as in the
        example below.

        :param dataset: The dataset to standardize. By default, this one. Either way, it returns a standardized copy.
        :param which: Which tensors to standardize, by (0-based) position. Defaults to ``(1,)``, the second tensor
         (e.g. the predictors, after :func:`split_measures`).
        :return: A standardized copy of ``dataset``.

        >>> ds_train, ds_val = ds.train_val_split()
        >>> ds_train_std = ds_train.standardize()
        >>> ds_val_std = ds_train.standardize(dataset=ds_val)  # use train mean/std to avoid leakage
        """

        if isinstance(which, int):
            which = (which,)
        if not which:
            which = range(len(self.tensors))
        which = list(which)

        if dataset is None:
            dataset = self
        else:
            for i in which:
                assert dataset.measures[i] == self.measures[i], "dataset-measures must match"

        tensors = [x.clone() for x in dataset.tensors]
        for i in which:
            # get mean/std from self:
            m = self.tensors[i].nanmean([0, 1], keepdims=True)
            s = np.nanstd(self.tensors[i].numpy(), axis=(0, 1), keepdims=True, ddof=1)

            # standardize cloned:
            tensors[i] -= m
            tensors[i] /= s

        return dataset.with_new_tensors(*tensors)

    @property
    def sizes(self) -> Sequence:
        return [t.size() for t in self.tensors]

    @property
    def num_timesteps(self) -> int:
        return max(tensor.shape[1] for tensor in self.tensors)  # todo: why are we supporting this?

    # Subsetting ------------------------:
    @torch.no_grad()
    def train_val_split(self,
                        *args,
                        train_frac: float = None,
                        dt: Union[np.datetime64, dict] = None,
                        quiet: bool = False) -> Tuple['TimeSeriesDataset', 'TimeSeriesDataset']:
        """
        Splits the dataset in time, into a training set and a validation set. Pass either ``train_frac`` or ``dt``.

        :param train_frac: The proportion of each group's timesteps to keep for training, counted up to the group's
         last observation (its last timestep with a non-nan value on any measure). If neither ``train_frac`` nor
         ``dt`` is passed, it's .75.
        :param dt: The time to split at, which is the first time in the validation set. Pass a single time, or a
         dictionary of ``{group_name: time}``.
        :param quiet: If True, don't warn about groups that only have nans after the split.
        :return: Two ``TimeSeriesDataset`` objects, with the data before the split and from the split onwards.
        """
        if args:
            raise TypeError(
                f"`train_val_split` takes no positional args but {len(args)} {'were' if len(args) > 1 else 'was'} provided"
            )

        # get split times:
        if dt is None:
            if train_frac is None:
                train_frac = .75
            assert 0 < train_frac < 1
            # for each group, find the last non-nan, take `frac` of that to find the train/val split point:
            split_idx = np.array([int((dur - 1) * train_frac) for dur in self.get_durations()], dtype='int')
            _times = self.times(0)
            split_times = np.array([_times[i, t] for i, t in enumerate(split_idx)])
        else:
            if train_frac is not None:
                raise TypeError("Can pass only one of `train_frac`, `dt`.")
            if isinstance(dt, dict):
                split_times = np.array([dt[group_name] for group_name in self.group_names],
                                       dtype='datetime64[ns]' if self.dt_unit else 'int')
            else:
                if self.dt_unit:
                    if isinstance(dt, datetime.datetime):  # base
                        dt = np.datetime64(dt)
                    if hasattr(dt, 'to_datetime64'):  # pandas
                        dt = dt.to_datetime64()
                    if not isinstance(dt, np.datetime64):
                        raise ValueError(f"`dt` is not datetimelike, but dataset has non-null dt_unit `{self.dt_unit}`")
                split_times = np.full(shape=len(self.group_names), fill_value=dt)

        # val:
        val_dataset = self.with_new_start_times(split_times, quiet=quiet)

        # train:
        train_tensors = []
        for i, tens in enumerate(self.tensors):
            train = tens.clone()
            train[np.where(self.times(i) >= split_times[:, None])] = float('nan')
            if i == 0:
                not_all_nan = (~torch.isnan(train)).sum((0, 2))
                last_good_idx = true1d_idx(not_all_nan).max()
            train = train[:, :(last_good_idx + 1), :]
            train_tensors.append(train)
        # TODO: replace padding nans for all but first tensor?
        # TODO: reduce width of 0> tensors based on width of 0 tensor?
        train_dataset = self.with_new_tensors(*train_tensors)

        return train_dataset, val_dataset

    def with_new_start_times(self,
                             start_times: Union[datetime.datetime, np.datetime64, np.ndarray, Sequence],
                             n_timesteps: Optional[int] = None,
                             quiet: bool = False) -> 'TimeSeriesDataset':
        """
        Drops each group's data before a new start time.

        :param start_times: The new start time for each group, or a single time for all groups.
        :param n_timesteps: The number of timesteps in the output. Groups are truncated or nan-padded to this. By
         default, it's whatever the longest group needs.
        :param quiet: If True, don't warn about groups that only have nans after their new start time.
        :return: A new :class:`.TimeSeriesDataset`.
        """
        if isinstance(start_times, (datetime.datetime, np.datetime64)):
            start_times = np.full(len(self.group_names), start_times, dtype='datetime64[ns]' if self.dt_unit else 'int')
        new_tensors = []
        for i, tens in enumerate(self.tensors):
            times = self.times(i)
            new_tens = []
            for g, (new_time, old_times) in enumerate(zip(start_times, times)):
                if (old_times <= new_time).all():
                    if not quiet:
                        warn(f"{new_time} is later than all the times for group {self.group_names[g]}")
                    new_tens.append(tens[[g], 0:0])
                    continue
                elif (old_times > new_time).all():
                    if not quiet:
                        warn(f"{new_time} is earlier than all the times for group {self.group_names[g]}")
                    new_tens.append(tens[[g], 0:0])
                    continue
                # drop if before new_time:
                g_tens = tens[g, true1d_idx(old_times >= new_time)]
                # drop if after last nan:
                all_nan, _ = torch.min(torch.isnan(g_tens), 1)
                if all_nan.all():
                    if not quiet:
                        warn(f"Group '{self.group_names[g]}' (tensor {i}) has only `nans` after {new_time}")
                    end_idx = 0
                else:
                    end_idx = true1d_idx(~all_nan).max() + 1
                new_tens.append(g_tens[:end_idx].unsqueeze(0))
            new_tens = ragged_cat(new_tens, ragged_dim=1, cat_dim=0)
            if n_timesteps:
                if new_tens.shape[1] > n_timesteps:
                    new_tens = new_tens[:, :n_timesteps, :]
                else:
                    tmp = torch.empty((new_tens.shape[0], n_timesteps, new_tens.shape[2]), dtype=new_tens.dtype)
                    tmp[:] = float('nan')
                    tmp[:, :new_tens.shape[1], :] = new_tens
                    new_tens = tmp
            new_tensors.append(new_tens)
        return type(self)(
            *new_tensors,
            group_names=self.group_names,
            start_times=start_times,
            measures=self.measures,
            dt_unit=self.dt_unit
        )

    def get_groups(self, groups: Sequence[Any]) -> 'TimeSeriesDataset':
        """
        Returns the subset of the dataset for the given groups. The output keeps this dataset's order of groups
        (not the order of ``groups``), and includes each group once.
        """
        return self[np.isin(self.group_names, groups)]

    def split_measures(self, *measure_groups) -> 'TimeSeriesDataset':
        """
        Splits the measures into separate tensors, e.g. the time-series' values and the predictors.

        :param measure_groups: Lists of measure-names, one per tensor in the output.
        :return: A :class:`.TimeSeriesDataset` with one tensor for each of ``measure_groups``.
        """
        concat_tensors = torch.cat(self.tensors, dim=2)

        idx_groups = []
        for measure_group in measure_groups:
            idx_groups.append([])
            for measure in measure_group:
                if measure not in self.all_measures:
                    raise ValueError(f"Measure '{measure}' not in dataset measures:\n{self.all_measures}")
                idx_groups[-1].append(self.all_measures.index(measure))

        return type(self)(
            *(concat_tensors[:, :, idxs] for idxs in idx_groups),
            start_times=self.start_times,
            group_names=self.group_names,
            measures=measure_groups,
            dt_unit=self.dt_unit
        )

    def __getitem__(self, item: Union[int, Sequence, slice]) -> 'TimeSeriesDataset':
        if isinstance(item, int):
            item = [item]
        return type(self)(
            *super().__getitem__(item),
            group_names=self.group_names[item],
            start_times=self.start_times[item],
            measures=self.measures,
            dt_unit=self.dt_unit
        )

    # Creation/Transformation ------------------------:
    def to_dataframe(self,
                     group_colname: str = 'group',
                     time_colname: str = 'time'
                     ) -> 'DataFrame':

        return self.tensor_to_dataframe(
            tensor=ragged_cat(self.tensors, ragged_dim=1, cat_dim=2),
            times=self.times(),
            group_names=self.group_names,
            group_colname=group_colname,
            time_colname=time_colname,
            measures=self.all_measures
        )

    @staticmethod
    @torch.no_grad()
    def tensor_to_dataframe(tensor: Tensor,
                            times: np.ndarray,
                            group_names: Sequence,
                            group_colname: str,
                            time_colname: str,
                            measures: Sequence[str]) -> 'DataFrame':
        from pandas import DataFrame

        tensor = tensor.cpu().numpy()
        num_groups, num_times, num_measures = tensor.shape
        assert num_groups == len(group_names)
        assert num_groups == len(times)
        assert num_times <= times.shape[1]
        assert num_measures == len(measures)

        all_nan_per_row = np.all(np.isnan(tensor), axis=2)
        all_nan_groups = all_nan_per_row.all(axis=1)

        if all_nan_groups.any():
            warn(f"Groups have only missing values:{[name for name, flag in zip(group_names, all_nan_groups) if flag]}")

        valid_idxs = np.where(~all_nan_groups)[0]
        if not len(valid_idxs):
            return DataFrame(columns=list(measures) + [group_colname, time_colname])

        # last valid timestep + 1 per group, found by scanning backwards
        not_all_nan = ~all_nan_per_row[valid_idxs]
        end_idxs = num_times - not_all_nan[:, ::-1].argmax(axis=1)

        # build output arrays first, then one DataFrame constructor (avoids per-group concat overhead)
        n_rows = end_idxs.sum()
        values_out = np.empty((n_rows, num_measures), dtype=tensor.dtype)
        times_out = np.empty(n_rows, dtype=times.dtype)
        groups_out = np.empty(n_rows, dtype=object)

        pos = 0
        for grp_idx, grp_len in zip(valid_idxs, end_idxs):
            values_out[pos:pos + grp_len] = tensor[grp_idx, :grp_len]
            times_out[pos:pos + grp_len] = times[grp_idx, :grp_len]
            groups_out[pos:pos + grp_len] = group_names[grp_idx]
            pos += grp_len

        df = DataFrame(values_out, columns=list(measures))
        df[group_colname] = groups_out
        df[time_colname] = times_out
        return df

    @classmethod
    def from_dataframe(cls,
                       dataframe: 'DataFrame',
                       group_colname: Optional[str],
                       time_colname: str,
                       dt_unit: Optional[str],
                       measure_colnames: Optional[Sequence[str]] = None,
                       X_colnames: Optional[Sequence[str]] = None,
                       y_colnames: Optional[Sequence[str]] = None,
                       pad_X: Union[float, str, None] = 'ffill',
                       dtype: torch.dtype = torch.float32,
                       device: Optional[torch.device] = None,
                       transform: Union['Transform', dict[str, 'Transform'], None] = None) -> 'TimeSeriesDataset':
        """
        Creates a dataset from a long-format dataframe. Each group's series starts at its first time, and the times
        in between are filled in, so missing rows become nans.

        :param dataframe: A pandas ``DataFrame`` with one row per group and time.
        :param group_colname: The name of the column with the group (i.e. which time-series each row belongs to).
        :param time_colname: The name of the column with the time.
        :param dt_unit: How far we advance with each timestep, as a ``numpy.timedelta64`` or a string that's converted
         to one (e.g. ``'D'``). Pass None if the times are integers rather than datetimes.
        :param measure_colnames: The names of the columns with the time-series' values. Pass either these, or
         ``y_colnames`` and ``X_colnames``.
        :param X_colnames: The names of the columns with predictors. With these, the output has two tensors: the
         time-series' values (``y_colnames``) and the predictors.
        :param y_colnames: The names of the columns with the time-series' values, when you also pass ``X_colnames``.
        :param pad_X: How to fill in the predictors after a series ends. Series of unequal length are left-aligned,
         so shorter ones are padded at the end. The default, ``'ffill'``, carries each series' last predictors
         forward. A number pads with that value, and None leaves them missing (nan).
        :param transform: Transforms measures before modeling, e.g. a :class:`.LogTransform`. Pass a single
         :class:`.Transform` for all of the time-series' measures (``y_colnames``, or all of ``measure_colnames``; never
         ``X_colnames``), or a dictionary of ``{measure: Transform}``. Pass the same argument to
         :func:`Predictions.to_dataframe`, to map the predictions and actuals back to the original scale.
        :return: A :class:`TimeSeriesDataset`.
        """

        if X_colnames is not None:
            X_colnames = list(X_colnames)
        if y_colnames is not None:
            y_colnames = list(y_colnames)
        if measure_colnames is not None:
            measure_colnames = list(measure_colnames)

        if measure_colnames is None:
            if y_colnames is None or X_colnames is None:
                raise ValueError("Must pass either `measure_colnames` or `X_colnames` & `y_colnames`")
            if isinstance(y_colnames, str):
                y_colnames = [y_colnames]
                warn(f"`y_colnames` should be a list of strings not a string; interpreted as `{y_colnames}`.")

            measure_colnames = list(y_colnames) + list(X_colnames)
        else:
            if X_colnames is not None or y_colnames is not None:
                raise ValueError("If passing `measure_colnames` do not pass `X_colnames` or `y_colnames`.")
            if isinstance(measure_colnames, str):
                measure_colnames = [measure_colnames]
                warn(f"`measure_colnames` should be list of strings not a string; interpreted as `{measure_colnames}`.")

        if group_colname is None:
            dataframe = dataframe.assign(_group=1)
            group_colname = '_group'
        assert isinstance(group_colname, str)
        assert isinstance(time_colname, str)
        assert len(measure_colnames) == len(set(measure_colnames))

        if transform is not None:
            dataframe = _apply_transforms(
                dataframe, transform, measures=measure_colnames if y_colnames is None else y_colnames
            )

        # sort by time:
        dataframe = dataframe.sort_values(time_colname)

        for measure_colname in measure_colnames:
            if measure_colname not in dataframe.columns:
                raise ValueError(f"'{measure_colname}' not in dataframe.columns:\n{dataframe.columns}'")

        # first pass for info:
        arrays, time_idxs, group_names, start_times = [], [], [], []
        for g, df in dataframe.groupby(group_colname, sort=True):
            # group-names:
            group_names.append(g)

            # times:
            times = df[time_colname].values
            assert len(times) == len(set(times)), f"Group {g} has duplicate times"
            min_time = times[0]
            start_times.append(min_time)
            if dt_unit is None:
                time_idx = (times - min_time).astype('int64')
            else:
                if not isinstance(dt_unit, np.timedelta64):
                    dt_unit = np.timedelta64(1, dt_unit)
                time_idx = (times - min_time) // dt_unit
            time_idxs.append(time_idx)

            # values:
            arrays.append(df.loc[:, measure_colnames].values)

        # second pass organizes into tensor
        time_len = max(time_idx[-1] + 1 for time_idx in time_idxs)
        tens = torch.empty((len(arrays), time_len, len(measure_colnames)), dtype=dtype)
        tens[:] = float('nan')
        for i, (array, time_idx) in enumerate(zip(arrays, time_idxs)):
            tens[i, time_idx, :] = torch.tensor(array, dtype=dtype)
        tens = tens.to(device=device)

        dataset = cls(
            tens,
            group_names=group_names,
            start_times=start_times,
            measures=[measure_colnames],
            dt_unit=dt_unit
        )

        if X_colnames is not None:
            dataset = dataset.split_measures(y_colnames, X_colnames)
            y, X = dataset.tensors
            if isinstance(pad_X, str) and pad_X == 'ffill':
                for i, time_idx in enumerate(time_idxs):
                    max_idx = time_idx.max()
                    X[i, (max_idx + 1):, :] = X[i, max_idx, :]
            elif pad_X is not None:
                for i, time_idx in enumerate(time_idxs):
                    pad_idx = time_idx.max() + 1
                    X[i, pad_idx:, :] = pad_X

        return dataset

    def with_new_tensors(self, *tensors: Tensor) -> 'TimeSeriesDataset':
        """
        Returns a copy of this dataset with different tensors, but the same groups, times and measures.
        """
        return type(self)(
            *tensors,
            group_names=self.group_names,
            start_times=self.start_times,
            measures=self.measures,
            dt_unit=self.dt_unit
        )

    # Util/Private ------------------------
    def times(self, which: Optional[int] = None) -> np.ndarray:
        """
        Returns the time of each group and timestep, as a ``(num_groups, num_timesteps)`` array. The times are
        datetimes, or integers if ``dt_unit`` is None.

        :param which: For a dataset whose tensors have different numbers of timesteps, which tensor's timesteps to
         use. Defaults to the one with the most.
        """
        return self.get_dataset_times(
            start_times=self.start_times,
            num_timesteps=self.num_timesteps if which is None else self.tensors[which].shape[1],
            dt_unit=self.dt_unit
        )

    @classmethod
    def get_dataset_times(cls, start_times: np.ndarray, num_timesteps: int, dt_unit: Optional[np.timedelta64]):
        offsets = np.arange(0, num_timesteps) * (dt_unit if dt_unit else 1)
        return start_times[:, None] + offsets

    def datetimes(self) -> np.ndarray:
        return self.times()

    @property
    def start_datetimes(self) -> np.ndarray:
        return self.start_times

    @property
    def start_offsets(self) -> np.ndarray:
        return self.start_times

    @torch.no_grad()
    def get_durations(self, which: int = 0) -> np.ndarray:
        """
        Returns the length of each group's series, in the order of ``group_names``. Since the tensors are padded,
        this is how many timesteps each group has up to and including its last observation (its last timestep with a
        non-nan value on any measure).
        """
        any_measured_bool = ~torch.isnan(self.tensors[which]).all(2).cpu()
        last_measured_idx = np.array(
            [np.max(true1d_idx(any_measured_bool[g]).numpy(), initial=0) for g in range(len(self.group_names))],
            dtype='int'
        )
        return last_measured_idx + 1

    @torch.no_grad()
    def trimmed(self, using: int = 0) -> 'TimeSeriesDataset':
        """
        Returns a copy with the padding that no group needs removed. This is useful after subsetting a dataset,
        when the remaining series are all shorter than the longest one was.

        For example, with ``get_durations()`` you can split a dataset into long and short series:

        >>> ds_all = TimeSeriesDataset(x, group_names=group_names, start_times=start_dts)
        >>> durations = ds_all.get_durations()
        >>> ds_long = ds_all[durations >= 8784]  # >= a year
        >>> ds_short = ds_all[durations < 8784].trimmed()  # shorter than a year
        >>> assert ds_short.tensors.shape[0] < ds_long.tensors.shape[0]
        """
        last_dur = self.get_durations(using).max()
        new_tensors = [tens[:, :last_dur] for i, tens in enumerate(self.tensors)]
        return self.with_new_tensors(*new_tensors)


class TimeSeriesDataLoader(DataLoader):
    """
    A data-loader that yields batches of groups as :class:`.TimeSeriesDataset` objects, for data too large to fit in
    one. Usually you'd
    create one with :func:`TimeSeriesDataLoader.from_dataframe`.
    """

    def __init__(self,
                 dataset: '_DataFrameGroupByDataset',
                 batch_size: Optional[int],
                 dt_unit: Optional[str],
                 pad_X: Union[float, str, None] = 'ffill',
                 dtype: torch.dtype = torch.float32,
                 device: Optional[torch.device] = None,
                 **kwargs):

        self.X_colnames = dataset.X_colnames
        self.y_colnames = dataset.y_colnames
        self.group_colname = dataset.group_colname
        self.time_colname = dataset.time_colname
        self.dt_unit = dt_unit
        self.pad_X = pad_X
        self.dtype = dtype
        self.device = device

        if kwargs.pop('collate_fn', None) is not None:
            raise TypeError(
                f"{type(self).__name__} does not support custom `collate_fn`, please subclass and "
                f"override ``_collate_fn()``"
            )

        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            collate_fn=self._collate_fn,
            **kwargs
        )

    def _collate_fn(self, batch: Sequence[pd.DataFrame]) -> 'TimeSeriesDataset':
        df_group = pd.concat(batch).reset_index(drop=True)
        X_colnames = dfX = None
        if callable(self.X_colnames):
            dfX = self.X_colnames(df_group)
            if not dfX.index.equals(df_group.index):
                raise ValueError("`X_colnames` function must return a dataframe with the same index as the input.")
        elif self.X_colnames:
            dfX = df_group[self.X_colnames]
        df = df_group[[self.group_colname, self.time_colname] + list(self.y_colnames)]
        if dfX is not None:
            X_colnames = dfX.columns.tolist()
            df = pd.concat([df, dfX], axis=1)
        return TimeSeriesDataset.from_dataframe(
            df,
            group_colname=self.group_colname,
            time_colname=self.time_colname,
            dt_unit=self.dt_unit,
            y_colnames=self.y_colnames,
            X_colnames=X_colnames,
            pad_X=self.pad_X,
            dtype=self.dtype,
            device=self.device
        )

    @classmethod
    def from_dataframe(cls,
                       dataframe: 'DataFrame',
                       group_colname: str,
                       time_colname: str,
                       dt_unit: Optional[str],
                       measure_colnames: Optional[Sequence[str]] = None,
                       X_colnames: Optional[Union[Sequence[str], Callable]] = None,
                       y_colnames: Optional[Sequence[str]] = None,
                       pad_X: Union[float, str, None] = 'ffill',
                       dtype: torch.dtype = torch.float32,
                       device: Optional[torch.device] = None,
                       transform: Union['Transform', dict[str, 'Transform'], None] = None,
                       **kwargs) -> 'TimeSeriesDataLoader':
        """
        Creates a data-loader from a long-format dataframe. Each batch is built from its groups' rows, as in
        :func:`TimeSeriesDataset.from_dataframe`.

        :param dataframe: A pandas ``DataFrame`` with one row per group and time.
        :param group_colname: The name of the column with the group (i.e. which time-series each row belongs to).
        :param time_colname: The name of the column with the time.
        :param dt_unit: How far we advance with each timestep, as a ``numpy.timedelta64`` or a string that's converted
         to one (e.g. ``'D'``). Pass None if the times are integers rather than datetimes.
        :param measure_colnames: The names of the columns with the time-series' values. Pass either these, or
         ``y_colnames`` and ``X_colnames``.
        :param X_colnames: The names of the columns with predictors. Or, a function that takes a batch's dataframe
         and returns a dataframe of predictors, with the same index. A function lets you build memory-heavy
         predictors one batch at a time, rather than for the whole dataset.
        :param y_colnames: The names of the columns with the time-series' values, when you also pass ``X_colnames``.
        :param pad_X: How to fill in the predictors after a series ends. Series of unequal length are left-aligned,
         so shorter ones are padded at the end. The default, ``'ffill'``, carries each series' last predictors
         forward. A number pads with that value, and None leaves them missing (nan).
        :param dtype: The dtype for returned tensors.
        :param device: The device for returned tensors. With a GPU, it may be more efficient to leave this as-is, and
         send each batch to the GPU in your training loop.
        :param transform: Transforms measures before modeling: see :func:`TimeSeriesDataset.from_dataframe`. It's
         applied once, to the whole dataframe, not per batch.
        :param kwargs: Other arguments passed to ``torch.utils.data.DataLoader``, e.g. ``batch_size``.
        :return: An iterable that yields :class:`TimeSeriesDataset` objects.
        """
        if transform is not None:
            dataframe = _apply_transforms(dataframe, transform, measures=list(measure_colnames or y_colnames))

        return cls(
            dataset=_DataFrameGroupByDataset(
                df=dataframe,
                group_colname=group_colname,
                time_colname=time_colname,
                y_colnames=measure_colnames or y_colnames,
                X_colnames=X_colnames
            ),
            dt_unit=dt_unit,
            pad_X=pad_X,
            dtype=dtype,
            device=device,
            **kwargs
        )


class _DataFrameGroupByDataset(Dataset):
    """
    A dataset of each group's rows of a dataframe, for ``TimeSeriesDataLoader`` to collate into batches.
    """

    def __init__(self,
                 df: pd.DataFrame,
                 group_colname: str,
                 time_colname: str,
                 y_colnames: Sequence[str],
                 X_colnames: Optional[Union[Sequence[str], Callable]]):
        self.group_colname = group_colname
        self.time_colname = time_colname
        self.y_colnames = y_colnames
        self.X_colnames = X_colnames
        self.group_dfs = {g: dfg for g, dfg in df.groupby(self.group_colname, sort=False)}
        self.groups = df[group_colname].dropna().unique()

    def __len__(self) -> int:
        return len(self.group_dfs)

    def __getitem__(self, idx) -> TimeSeriesDataset:
        raise NotImplementedError

    def __getitems__(self, indices: list) -> Sequence[pd.DataFrame]:
        group_names = [self.groups[idx] for idx in indices]
        return [self.group_dfs[group_name] for group_name in group_names]


def complete_times(data: 'DataFrame',
                   group_colnames: Union[str, Sequence[str]],
                   time_colname: Optional[str] = None,
                   dt_unit: Optional[str] = None,
                   max_dt_colname: Optional[str] = None):
    """
    Adds a row for each missing time within each group's series, so that implicit missing values become explicit
    (nan). Each group's first and last times stay the same.

    :param data: A pandas dataframe with time-series in long format.
    :param group_colnames: The column name(s) for the groups.
    :param time_colname: The column name for the times. If not given, we guess it from common names.
    :param dt_unit: The time between rows, passed to ``pandas.date_range``. If not given, we guess it from the
     smallest difference between times.
    :param max_dt_colname: Optionally, a column with each group's last time, to use instead of its actual last time
     (e.g. to extend series that ended early).
    :return: The dataframe with the missing rows added.
    """
    import pandas as pd

    if isinstance(group_colnames, str):
        group_colnames = [group_colnames]
    else:
        group_colnames = list(group_colnames)
    if max_dt_colname and max_dt_colname not in group_colnames:
        assert (data.groupby(group_colnames)[max_dt_colname].nunique() == 1).all()
        group_colnames.append(max_dt_colname)

    if time_colname is None:
        for col in ('datetime', 'date', 'timestamp', 'time', 'dt'):
            if col in data.columns:
                time_colname = col
                break
        if time_colname is None:
            raise ValueError("Unable to guess `time_colname`, please pass")
    if dt_unit is None:
        diffs = data[time_colname].drop_duplicates().sort_values().diff()
        dt_unit = diffs.min()
        if dt_unit != diffs.value_counts().index[0]:
            raise ValueError("Unable to guess dt_unit, please pass")
    elif dt_unit == 'W':
        # pd.date_range behaves oddly with freq='W'
        # (e.g. does not match behavior of `my_dates.to_period('W').dt.to_timestamp()`)
        dt_unit = pd.Timedelta('7 days 00:00:00')

    df_group_summary = (data
                        .groupby(group_colnames)
                        .agg(_min=(time_colname, 'min'), _max=(time_colname, 'max'))
                        .reset_index())
    if max_dt_colname:
        df_group_summary['_max'] = df_group_summary[max_dt_colname]

    max_of_maxes = df_group_summary['_max'].max()

    df_grid = pd.DataFrame({time_colname: pd.date_range(data[time_colname].min(), max_of_maxes, freq=dt_unit)})

    # cross-join for all times to all groups (todo: not very memory efficient)
    df_cj = df_grid.merge(df_group_summary, how='cross')
    # filter to min/max for each group
    df_cj = (df_cj
             .loc[df_cj[time_colname].between(df_cj['_min'], df_cj['_max']), group_colnames + [time_colname]]
             .reset_index(drop=True))
    return df_cj.merge(data, how='left', on=group_colnames + [time_colname])


def _apply_transforms(dataframe: 'DataFrame',
                      transform: Union['Transform', dict[str, 'Transform']],
                      measures: Sequence[str]) -> 'DataFrame':
    """
    Applies ``Transform.transform()`` to the measures' columns of ``dataframe``. ``transform`` is either a single
    ``Transform`` for all of ``measures``, or a ``{measure: Transform}`` dictionary whose keys must be in ``measures``.
    """
    from torchcast.state_space.transforms import Transform

    if isinstance(transform, Transform):
        transforms = {m: transform for m in measures}
    elif isinstance(transform, dict):
        transforms = dict(transform)
        unknown = set(transforms) - set(measures)
        if unknown:
            raise ValueError(f"`transform` has measures not in the time-series' measures ({list(measures)}): {unknown}")
    else:
        raise TypeError(f"Expected `transform` to be a `Transform` or a dict of them, got {type(transform)}")
    with torch.no_grad():
        return dataframe.assign(**{
            m: t.transform(torch.as_tensor(dataframe[m].values, dtype=torch.float64)).numpy()
            for m, t in transforms.items()
        })
