import math
from typing import Union, Optional, TYPE_CHECKING
import numpy as np
import torch

if TYPE_CHECKING:
    from pandas import DataFrame, Series


def add_season_features(data: 'DataFrame',
                        K: int,
                        period: Union[np.timedelta64, str],
                        time_colname: Optional[str] = None) -> 'DataFrame':
    """
    Adds fourier-series features of a datetime column to ``data``, for use as predictors of seasonal patterns.

    :param data: A dataframe with a datetime column.
    :param K: The number of sine/cosine pairs. Higher ``K`` can capture more flexible seasonal patterns.
    :param period: The length of the seasonal cycle, as a ``np.timedelta64`` or one of 'weekly', 'yearly', 'daily'.
    :param time_colname: The name of the datetime column. By default, we use the first of 'datetime', 'date',
     'timestamp', 'time', 'dt' that's in ``data``.
    :return: A copy of ``data`` with ``K * 2`` more columns. If they're already all there, it's returned as-is.
    """
    from pandas import concat

    if time_colname is None:
        try:
            time_colname = next(col for col in ('datetime', 'date', 'timestamp', 'time', 'dt') if col in data.columns)
        except StopIteration:
            raise ValueError("Unable to guess `time_colname`, please pass")
    df_season = fourier_model_mat(data[time_colname].values, K=K, period=period, output_fmt='dataframe')
    already = df_season.columns.isin(data.columns)
    if already.all():
        return data.copy(deep=False)
    elif already.any():
        raise RuntimeError(
            f"Some, but not all, of the following columns are already in `data`:\n{df_season.columns.tolist()}"
        )
    df_season.index = data.index
    return concat([data, df_season], axis=1)


def fourier_model_mat(datetimes: Union[np.ndarray, 'Series'],
                      K: int,
                      period: Union[np.timedelta64, str],
                      output_fmt: str = 'float64') -> np.ndarray:
    """
    Computes fourier-series features of datetimes: ``K`` sine/cosine pairs for a seasonal cycle of length ``period``.

    :param datetimes: An array of datetimes.
    :param K: The number of sine/cosine pairs.
    :param period: The length of the seasonal cycle, as a ``np.timedelta64`` or one of 'weekly', 'yearly', 'daily'.
    :param output_fmt: A numpy dtype, or 'dataframe' to get a dataframe with named columns.
    :return: A ``(len(datetimes), K * 2)`` array, or a dataframe.
    """
    # parse period:
    name = 'fourier'
    if isinstance(period, str):
        name = period
        if period == 'weekly':
            period = np.timedelta64(7, 'D')
        elif period == 'yearly':
            period = np.timedelta64(int(365.25 * 24), 'h')
        elif period == 'daily':
            period = np.timedelta64(24, 'h')
        else:
            raise ValueError("Unrecognized `period`.")

    orig_index = None
    if not isinstance(datetimes, np.ndarray) and isinstance(getattr(datetimes, 'values', None), np.ndarray):
        orig_index = getattr(datetimes, 'index', None)
        datetimes = datetimes.values

    output_dataframe = (output_fmt.lower() == 'dataframe')
    if output_dataframe:
        if len(datetimes.shape) == 2 and datetimes.shape[1] == 1:
            datetimes = datetimes.squeeze(-1)
        output_fmt = 'float64'

    period_int = int(period / np.timedelta64(1, 'ns'))
    time_int = (datetimes.astype("datetime64[ns]") - np.datetime64(0, 'ns')).astype('int64')

    # fourier matrix:
    out_shape = tuple(datetimes.shape) + (K * 2,)
    out = np.empty(out_shape, dtype=output_fmt)
    columns = []
    for idx in range(K):
        k = idx + 1
        for is_cos in range(2):
            val = 2. * np.pi * k * time_int / period_int
            out[..., idx * 2 + is_cos] = np.sin(val) if is_cos == 0 else np.cos(val)
            columns.append(f"{name}_K{k}_{'cos' if is_cos else 'sin'}")

    if output_dataframe:
        if len(out_shape) > 2:
            raise ValueError("Cannot output dataframe when input is 2+D array.")
        from pandas import DataFrame
        out = DataFrame(out, columns=columns, index=orig_index)

    return out
