"""Общий протокол временной оценки для основного каталога и пилота CLIP."""

from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.preprocessing import normalize

from src.evaluation.metrics import (
    average_precision_at_k,
    catalog_coverage_at_k,
    ndcg_at_k,
    recall_at_k,
)
from src.features.categorical import top_k_positions


K = 12
HALF_LIFE_DAYS = 3
ONEHOT_WEIGHT = 0.25
CLIP_WEIGHT = 0.75
RECENT_DAYS = 7
CHUNK_SIZE = 500_000

CATEGORY_FIELDS = [
    "product_type_name",
    "colour_group_name",
    "graphical_appearance_name",
    "garment_group_name",
    "product_group_name",
    "perceived_colour_value_name",
    "perceived_colour_master_name",
    "department_name",
    "index_name",
    "section_name",
]


@dataclass
class EvaluationWindow:
    cutoff: str
    end: str
    actual: pd.Series
    history: pd.DataFrame
    global_counts: Counter
    recent_counts: Counter
    n_target_transactions: int


def transaction_chunks(root: Path):
    return pd.read_csv(
        root / "data/raw/transactions_train.csv",
        usecols=["t_dat", "customer_id", "article_id"],
        dtype="string[pyarrow]",
        chunksize=CHUNK_SIZE,
    )


def load_window(root: Path, cutoff: str, end: str, target_catalog=None) -> EvaluationWindow:
    """История строго до среза, покупки после среза задают ответы."""
    recent_start = (date.fromisoformat(cutoff) - timedelta(days=RECENT_DAYS)).isoformat()
    global_counts = Counter()
    recent_counts = Counter()
    target_parts = []
    for chunk in transaction_chunks(root):
        dates = chunk["t_dat"]
        train = chunk.loc[dates.lt(cutoff)]
        global_counts.update(train["article_id"].value_counts().to_dict())
        recent = train.loc[train["t_dat"].ge(recent_start), "article_id"]
        recent_counts.update(recent.value_counts().to_dict())
        targets = chunk.loc[dates.ge(cutoff) & dates.lt(end), ["customer_id", "article_id"]]
        if target_catalog is not None:
            targets = targets.loc[targets["article_id"].isin(target_catalog)]
        target_parts.append(targets)

    targets = pd.concat(target_parts, ignore_index=True)
    actual = targets.groupby("customer_id")["article_id"].agg(set)
    history_parts = []
    for chunk in transaction_chunks(root):
        keep = chunk["t_dat"].lt(cutoff) & chunk["customer_id"].isin(actual.index)
        history_parts.append(chunk.loc[keep])
    history = pd.concat(history_parts, ignore_index=True)
    return EvaluationWindow(cutoff, end, actual, history, global_counts, recent_counts, len(targets))


def load_features(root: Path, window: EvaluationWindow):
    """Те же 10 категорий и TF-IDF, что в 06 и 08."""
    articles = pd.read_csv(
        root / "data/raw/articles.csv",
        usecols=["article_id", "prod_name", "detail_desc", *CATEGORY_FIELDS],
        dtype={"article_id": "string"},
    ).set_index("article_id")
    articles = articles.loc[articles.index.isin(window.global_counts)]
    assert len(articles) == len(window.global_counts)
    categorical = pd.get_dummies(
        articles[CATEGORY_FIELDS], dtype=np.float32, sparse=True
    ).sparse.to_coo().tocsr()
    descriptions = (articles["prod_name"].fillna("") + " " + articles["detail_desc"].fillna("")).str.strip()
    text = TfidfVectorizer(min_df=2, max_features=20_000, dtype=np.float32).fit_transform(descriptions)
    return articles.index, categorical, text


def weighted_history(history, users, items, cutoff, dtype=np.float32):
    """Каждая покупка добавляет вес в матрицу пользователь × артикул."""
    rows = users.get_indexer(history["customer_id"])
    cols = items.get_indexer(history["article_id"])
    age = (pd.Timestamp(cutoff) - pd.to_datetime(history["t_dat"], format="%Y-%m-%d")).dt.days
    assert (rows >= 0).all() and (cols >= 0).all() and age.gt(0).all()
    # Сдвиг отсчёта к последней покупке предотвращает обнуление всей давней истории.
    age_gap = (age - age.groupby(history["customer_id"]).transform("min")).to_numpy(dtype=dtype)
    weights = np.exp2(-age_gap / HALF_LIFE_DAYS)
    counts = csr_matrix((weights, (rows, cols)), shape=(len(users), len(items)))
    totals = np.asarray(counts.sum(axis=1)).ravel()
    return counts, totals


def base_profiles(window, features, user_ids):
    item_ids, categorical, text = features
    history = window.history.loc[window.history["customer_id"].isin(user_ids)]
    counts, totals = weighted_history(history, user_ids, item_ids, window.cutoff)
    inverse = 1 / np.where(totals > 0, totals, 1)
    profiles = [
        normalize((counts @ item_matrix).multiply(inverse[:, None]).tocsr())
        for item_matrix in (categorical, text)
    ]
    return profiles, totals > 0


def base_scores(profiles, candidates, rows):
    categorical, text = profiles
    cat_items, text_items = candidates
    return (ONEHOT_WEIGHT * linear_kernel(categorical[rows], cat_items)
            + (1 - ONEHOT_WEIGHT) * linear_kernel(text[rows], text_items))


def full_catalog_recommendations(window, features, batch_size=100):
    item_ids, categorical, text = features
    catalog = item_ids.to_numpy()
    profiles, has_history = base_profiles(window, features, window.actual.index)
    candidates = (normalize(categorical), normalize(text))
    top_global = [item for item, _ in window.global_counts.most_common(K)]
    top_recent = [item for item, _ in window.recent_counts.most_common(K)]
    n_users = len(window.actual)
    recommendations = np.tile(np.asarray(top_recent, dtype=object), (n_users, 1))
    warm_rows = np.flatnonzero(has_history)
    for start in range(0, len(warm_rows), batch_size):
        rows = warm_rows[start:start + batch_size]
        positions = top_k_positions(base_scores(profiles, candidates, rows), K)
        recommendations[rows] = catalog[positions]
        processed = start + len(rows)
        if processed % 20_000 == 0 or processed == len(warm_rows):
            print(f"Обработано {processed:,} из {len(warm_rows):,} покупателей с историей", flush=True)
    return {
        "Global Popularity": np.tile(np.asarray(top_global, dtype=object), (n_users, 1)),
        "Recent Popularity": np.tile(np.asarray(top_recent, dtype=object), (n_users, 1)),
        "One-Hot + TF-IDF (полураспад 3 дня)": recommendations,
    }, has_history


def photo_pilot(window, features, root: Path):
    item_ids, categorical, text = features
    with np.load(root / "outputs/embeddings/clip_pilot.npz", allow_pickle=False) as archive:
        photo_ids = pd.Index(archive["article_ids"], dtype="string", name="article_id")
        embeddings = normalize(archive["embeddings"])
    assert photo_ids.is_unique and len(embeddings) == len(photo_ids)
    photo_positions = item_ids.get_indexer(photo_ids)
    assert (photo_positions >= 0).all()
    photo_set = set(photo_ids)
    pilot_targets = window.actual.map(lambda targets: targets & photo_set)
    actual = pilot_targets[pilot_targets.map(bool)]

    profile_history = window.history.loc[
        window.history["customer_id"].isin(actual.index)
        & window.history["article_id"].isin(photo_set)
    ]
    counts, totals = weighted_history(profile_history, actual.index, photo_ids, window.cutoff, np.float64)
    has_visual = totals > 0
    visual_profiles = np.zeros((len(actual), embeddings.shape[1]), dtype=np.float32)
    np.divide(counts @ embeddings, totals[:, None], out=visual_profiles, where=has_visual[:, None])

    profiles, has_history = base_profiles(window, features, actual.index)
    candidates = normalize(categorical[photo_positions]), normalize(text[photo_positions])
    scores = base_scores(profiles, candidates, slice(None))
    clip_scores = linear_kernel(normalize(visual_profiles[has_visual]), embeddings)
    visual_scores = (1 - CLIP_WEIGHT) * scores[has_visual] + CLIP_WEIGHT * clip_scores
    catalog = photo_ids.to_numpy()
    baseline = catalog[top_k_positions(scores, K)]
    top_recent = sorted(photo_ids, key=lambda article: -window.recent_counts[article])[:K]
    baseline[~has_history] = top_recent
    hybrid = baseline.copy()
    hybrid[has_visual] = catalog[top_k_positions(visual_scores, K)]
    assert np.array_equal(baseline[~has_visual], hybrid[~has_visual])
    recommendations = {"One-Hot + TF-IDF": baseline, "One-Hot + TF-IDF + CLIP": hybrid}
    return actual, photo_ids, recommendations, has_visual, has_history


def ranking_metrics(actual, predictions, catalog):
    user_scores = np.asarray([
        (recall_at_k(targets, top, K), average_precision_at_k(targets, top, K),
         ndcg_at_k(targets, top, K))
        for targets, top in zip(actual, predictions, strict=True)
    ])
    recall, mean_ap, ndcg = user_scores.mean(axis=0)
    return {
        "Recall@12": recall,
        "MAP@12": mean_ap,
        "NDCG@12": ndcg,
        "Catalog Coverage@12": catalog_coverage_at_k(predictions, catalog, K),
    }
