"""Загрузка CSV и потоковые агрегаты для первого EDA H&M."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TEXT = pd.StringDtype(storage="pyarrow")
ARTICLE_FIELDS = (
    "article_id", "product_code", "prod_name", "product_type_no",
    "product_type_name", "product_group_name", "graphical_appearance_no",
    "graphical_appearance_name", "colour_group_code", "colour_group_name",
    "perceived_colour_value_id", "perceived_colour_value_name",
    "perceived_colour_master_id", "perceived_colour_master_name", "department_no",
    "department_name", "index_code", "index_name", "index_group_no",
    "index_group_name", "section_no", "section_name", "garment_group_no",
    "garment_group_name", "detail_desc",
)
CUSTOMER_DTYPES = {
    "customer_id": TEXT,
    "FN": "UInt8",
    "Active": "UInt8",
    "club_member_status": TEXT,
    "fashion_news_frequency": TEXT,
    "age": "UInt8",
    "postal_code": TEXT,
}
TRANSACTION_DTYPES = {
    "t_dat": TEXT,
    "customer_id": TEXT,
    "article_id": TEXT,
    "price": "float64",
    "sales_channel_id": "UInt8",
}
CSV_OPTIONS = {"keep_default_na": False, "na_values": [""]}


def read_catalogs(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    articles = pd.read_csv(raw / "articles.csv", dtype=TEXT, **CSV_OPTIONS)
    customers = pd.read_csv(
        raw / "customers.csv", dtype=CUSTOMER_DTYPES, **CSV_OPTIONS
    )
    return articles, customers


def column_profile(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "dtype": frame.dtypes.map(repr),
        "missing_rows": frame.isna().sum(),
        "missing_share": frame.isna().mean(),
        "unique_non_missing": frame.nunique(),
    })


def scan_transactions(
    path: Path,
    customer_ids: pd.Index,
    article_ids: pd.Index,
    *,
    chunk_size: int,
    repeat_sample_percent: int,
) -> tuple[dict, dict[str, pd.Series], pd.DataFrame]:
    """Агрегирует весь файл, сохраняя построчно только выборку историй."""
    keys = {"customer_id": customer_ids, "article_id": article_ids}
    counts = {column: np.zeros(len(index), dtype=np.int64) for column, index in keys.items()}
    unknown = Counter({column: 0 for column in keys})
    missing = Counter({column: 0 for column in TRANSACTION_DTYPES})
    unknown_values = {column: set() for column in keys}
    days = Counter()
    channels = Counter()
    prices = set()
    num_rows = invalid_dates = 0
    sample_parts = []
    sampled = pd.util.hash_pandas_object(customer_ids, index=False).to_numpy() % 100
    sampled = sampled < repeat_sample_percent

    with pd.read_csv(
        path, dtype=TRANSACTION_DTYPES, usecols=list(TRANSACTION_DTYPES),
        chunksize=chunk_size, float_precision="round_trip", **CSV_OPTIONS,
    ) as chunks:
        for chunk in chunks:
            num_rows += len(chunk)
            missing.update(chunk.isna().sum().to_dict())
            dates = pd.to_datetime(chunk["t_dat"], format="%Y-%m-%d", errors="coerce")
            invalid_dates += int((chunk["t_dat"].notna() & dates.isna()).sum())
            days.update(dates.value_counts().to_dict())
            channels.update(chunk["sales_channel_id"].value_counts().to_dict())
            prices.update(chunk["price"].dropna().unique())

            positions = {}
            for column, index in keys.items():
                positions[column] = index.get_indexer(chunk[column])
                known = positions[column] >= 0
                unknown_rows = ~known & chunk[column].notna().to_numpy()
                unknown[column] += int(unknown_rows.sum())
                unknown_values[column].update(chunk.loc[unknown_rows, column].unique())
                np.add.at(counts[column], positions[column][known], 1)

            customer_pos, article_pos = positions["customer_id"], positions["article_id"]
            eligible = (customer_pos >= 0) & (article_pos >= 0) & dates.notna().to_numpy()
            chosen = np.flatnonzero(eligible)
            chosen = chosen[sampled[customer_pos[chosen]]]
            if chosen.size:
                sample = chunk.iloc[chosen][["price", "sales_channel_id"]].copy()
                sample["t_dat"] = dates.iloc[chosen].to_numpy()
                sample["customer"] = customer_pos[chosen].astype(np.int32)
                sample["article"] = article_pos[chosen].astype(np.int32)
                sample_parts.append(sample)

    daily = pd.Series(days, dtype="int64", name="transactions").sort_index()
    if not daily.empty:
        daily = daily.asfreq("D", fill_value=0)
    summary = {
        "rows": num_rows,
        "missing": pd.Series(missing, dtype="int64"),
        "unknown_ids": pd.Series(unknown, dtype="int64"),
        "unique": pd.Series({
            "t_dat": len(days),
            **{column: np.count_nonzero(counts[column]) + len(unknown_values[column])
               for column in keys},
            "price": len(prices),
            "sales_channel_id": len(channels),
        }, dtype="int64"),
        "invalid_dates": invalid_dates,
        "daily": daily,
        "channels": pd.Series(channels, dtype="int64").sort_index(),
        "sampled_customers": int(sampled.sum()),
    }
    purchase_counts = {
        column: pd.Series(counts[column], index=index, name="purchases")
        for column, index in keys.items()
    }
    sample = (
        pd.concat(sample_parts, ignore_index=True)
        if sample_parts else
        pd.DataFrame(columns=["price", "sales_channel_id", "t_dat", "customer", "article"])
    )
    return summary, purchase_counts, sample


def temporal_windows(daily: pd.Series, horizon_days: int = 7) -> pd.DataFrame:
    """Границы и число строк в непересекающихся интервалах [start, end)."""
    if daily.empty or len(daily) <= 2 * horizon_days:
        return pd.DataFrame(columns=["start", "end_exclusive", "transactions"])
    end = daily.index.max() + pd.Timedelta(days=1)
    horizon = pd.Timedelta(days=horizon_days)
    boundaries = [daily.index.min(), end - 2 * horizon, end - horizon, end]
    return pd.DataFrame(
        [
            {"start": start, "end_exclusive": stop,
             "transactions": int(daily.loc[(daily.index >= start) & (daily.index < stop)].sum())}
            for start, stop in zip(boundaries[:-1], boundaries[1:])
        ],
        index=pd.Index(["train", "validation", "test"], name="split"),
    )


def relative_photo_path(article_id: str) -> str:
    return f"images/{article_id[:3]}/{article_id}.jpg"
