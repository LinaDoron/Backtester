import numpy as np
import pandas as pd


def load_and_prep_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df["time"] = pd.to_datetime(df["time"], utc=True)  # Yahoo Finance timestamps are UTC
    df = df.set_index("time")
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # Convert to New York time; all Quarterly Theory / SMT windows are defined in NY time
    df.index = df.index.tz_convert("America/New_York")

    return add_quarterly_theory_labels(df)


def add_quarterly_theory_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Index must already be localized to America/New_York.

    1. True day (H1): [18:00, next 18:00). Labeled with the closing date.
       Monday 18:00 belongs to Tuesday's true day.
    2. Macro quarter (M15): 18:00–00:00, 00:00–06:00, 06:00–12:00, 12:00–18:00.
    3. Micro quarter (M5): each 6-hour macro quarter split into four 90-minute slices.
    4. Week (H4): Sunday 17:00 market open to Friday 17:00 close.
       Labeled with that week's Monday date.

    `macro_q` and `micro_q` carry full date prefixes so filtering on a label
    selects one specific historical window rather than every Q1 in history.
    """
    shifted = df.index.tz_localize(None) + pd.Timedelta(hours=6)
    df["true_date"] = shifted.strftime("%Y-%m-%d")

    hours = df.index.hour
    macro_name = pd.Series(
        np.select(
            [hours >= 18, hours < 6, hours < 12],
            ["Q1", "Q2", "Q3"],
            default="Q4",
        ),
        index=df.index,
    )
    df["macro_q"] = df["true_date"] + "_" + macro_name

    minutes_since_macro_start = (df.index.hour % 6) * 60 + df.index.minute
    micro_num = (minutes_since_macro_start // 90) + 1
    df["micro_q"] = df["macro_q"] + "_M" + pd.Series(micro_num, index=df.index).astype(str)

    # NY wall clock + 7h maps Sunday 17:00 to Monday 00:00
    week_clock = df.index.tz_localize(None) + pd.Timedelta(hours=7)
    week_start = week_clock.normalize() - pd.to_timedelta(week_clock.weekday, unit="D")
    df["week"] = week_start.strftime("%Y-%m-%d")

    return df
