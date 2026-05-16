"""FRED-MD data loading and stationarity transformations.

The FRED-MD CSV has a special structure:
    Row 1: column headers (sasdate, then indicator names)
    Row 2: 'Transform:' followed by stationarity codes (1-7)
    Row 3+: monthly data starting 1/1/1959

Stationarity transformation codes (from McCracken & Ng 2016):
    1 = no transformation
    2 = first difference: dx_t = x_t - x_{t-1}
    3 = second difference: d^2 x_t = (x_t - x_{t-1}) - (x_{t-1} - x_{t-2})
    4 = log: log(x_t)
    5 = first log difference: log(x_t) - log(x_{t-1})
    6 = second log difference: d^2 log(x_t)
    7 = first difference of percentage change
"""

from pathlib import Path
import numpy as np
import pandas as pd


def load_fred_md(csv_path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load FRED-MD CSV and return (raw data with DatetimeIndex, transform codes Series).

    Returns
    -------
    data : pd.DataFrame
        Index is monthly DatetimeIndex, columns are indicator names.
    codes : pd.Series
        Index matches data.columns, values in {1..7}.
    """
    # Read header separately to grab transform codes
    header = pd.read_csv(csv_path, nrows=2)
    codes = header.iloc[0, 1:].astype(int)  # skip 'Transform:' label cell
    codes.index = header.columns[1:]

    # Read data
    data = pd.read_csv(csv_path, skiprows=[1], parse_dates=["sasdate"])
    data = data.set_index("sasdate")
    data.index.name = "date"

    return data, codes


def apply_transform(series: pd.Series, code: int) -> pd.Series:
    """Apply stationarity transformation to a single series."""
    s = series.astype(float)
    if code == 1:
        return s
    elif code == 2:
        return s.diff()
    elif code == 3:
        return s.diff().diff()
    elif code == 4:
        return np.log(s)
    elif code == 5:
        return np.log(s).diff()
    elif code == 6:
        return np.log(s).diff().diff()
    elif code == 7:
        return (s / s.shift(1) - 1).diff()
    else:
        raise ValueError(f"Unknown transform code: {code}")


def transform_panel(data: pd.DataFrame, codes: pd.Series) -> pd.DataFrame:
    """Apply transformations to every column. Drops rows lost to differencing."""
    cols = {}
    for col in data.columns:
        if col not in codes.index:
            continue
        cols[col] = apply_transform(data[col], codes[col])
    transformed = pd.concat(cols, axis=1)
    # Drop initial rows where differencing creates NaN (worst case: code 3 or 6 loses 2)
    transformed = transformed.iloc[2:]
    return transformed


def clean_panel(
    panel: pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
    min_coverage: float = 0.95,
) -> pd.DataFrame:
    """Clean the transformed panel.

    Steps:
    1. Restrict to [start, end] if specified.
    2. Drop columns with less than min_coverage non-NaN observations.
    3. Forward-fill remaining short gaps (1-2 month gaps only).
    4. Drop any remaining rows with NaN.
    """
    df = panel.copy()
    if start is not None:
        df = df.loc[start:]
    if end is not None:
        df = df.loc[:end]

    coverage = df.notna().mean()
    keep_cols = coverage[coverage >= min_coverage].index
    df = df[keep_cols]

    df = df.ffill(limit=2)
    df = df.dropna()
    return df


if __name__ == "__main__":
    # Smoke test
    raw, codes = load_fred_md("data/raw/fred_md.csv")
    print(f"Loaded {raw.shape[0]} months x {raw.shape[1]} indicators")
    print(f"Transform code distribution:\n{codes.value_counts().sort_index()}")
    transformed = transform_panel(raw, codes)
    cleaned = clean_panel(transformed, start="1970-01-01")
    print(f"Clean panel: {cleaned.shape}")
