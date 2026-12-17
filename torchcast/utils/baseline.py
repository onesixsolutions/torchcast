from typing import Sequence, Union

import pandas as pd


def make_baseline(data: pd.DataFrame,
                  group_colnames: Sequence[str],
                  time_colname: str,
                  value_colname: str,
                  is_train: Union[str, callable],
                  lag: int,
                  smooth: int) -> pd.DataFrame:
    """
    Makes a simple baseline forecast to compare models against. Each group's forecast is its lagged (and optionally
    smoothed) value, using only the training rows, and repeated forward to cover the rest.

    :param data: The data to forecast.
    :param group_colnames: The column name(s) for the groups.
    :param time_colname: The column name for the times.
    :param value_colname: The column name for the values to forecast.
    :param is_train: Which rows are in the training set: the name of a boolean column, or a function that takes
     ``data`` and returns one.
    :param lag: How many timesteps to lag the values by. Each row must be one timestep: rows can't be skipped.
    :param smooth: The window for a rolling mean of the values, before lagging. 0 for no smoothing.
    :return: A dataframe of the non-training rows, with ``group_colnames``, ``time_colname`` and ``baseline``
     columns.
    """
    if isinstance(group_colnames, str):
        group_colnames = [group_colnames]

    if callable(is_train):
        data = data.assign(is_train=is_train)
        is_train = 'is_train'
    out = data[list(group_colnames) + [time_colname, value_colname, is_train]].reset_index(drop=True)

    if not out.groupby(group_colnames)[time_colname].is_monotonic_increasing.all():
        out = out.sort_values(time_colname).reset_index(drop=True)
    diffs = out.groupby(group_colnames)[time_colname].diff().drop_duplicates().dropna()
    if len(diffs) > 1:
        raise ValueError(
            "Currently this function only supports data without implicit missings (i.e. ``df[time_colname].diff()`` "
            "is always the same value except across groups)."
        )

    # avoid data-leakage:
    out[value_colname] = out[value_colname].where(out[is_train])

    # apply smoothing:
    if smooth:
        # @formatter:off
        out[value_colname] = (out
                              .groupby(group_colnames, sort=False)
                              [value_colname].rolling(window=smooth)
                              .mean()
                              .reset_index(level=tuple(range(len(group_colnames))), drop=True))
        # @formatter:on

    # create prediction (lagged value)
    out['baseline'] = out.groupby(group_colnames)[value_colname].shift(lag)
    del out[value_colname]

    # repeatedly apply lag to prediction to forecast into the future:
    prop_null = out.loc[~out[is_train], 'baseline'].isnull().mean()
    while True:
        last_prop_null = prop_null
        out['baseline'] = out['baseline'].fillna(out.groupby(group_colnames)['baseline'].shift(lag))
        prop_null = out.loc[~out[is_train], 'baseline'].isnull().mean()
        if prop_null == last_prop_null:
            break
        # print(prop_null)
    return out[~out.pop(is_train)].reset_index(drop=True)
