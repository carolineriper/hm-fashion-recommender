"""Профили пользователей и рекомендации по векторам товаров."""

import numpy as np
from scipy.sparse import sparray, spmatrix
from sklearn.metrics.pairwise import cosine_similarity


def top_k_positions(scores: np.ndarray, k: int = 12) -> np.ndarray:
    """Первые k позиций по убыванию оценки, при равенстве — по порядку каталога.

    Результат совпадает с np.argsort(-scores, kind="stable")[:, :k].
    partition находит порог топа, после чего сортируем только выбранные k товаров.
    """
    if not 1 <= k <= scores.shape[1]:
        raise ValueError("k должно быть от 1 до числа товаров.")

    thresholds = np.partition(scores, scores.shape[1] - k, axis=1)[:, -k]
    positions = np.empty((len(scores), k), dtype=np.int64)
    for row_number, (row, threshold) in enumerate(zip(scores, thresholds, strict=True)):
        # Все товары строго выше порога обязательно входят в топ.
        higher = np.flatnonzero(row > threshold)
        # На границе может быть много одинаковых оценок. Берём первые позиции
        # каталога, пока не наберём ровно k артикулов.
        tied = np.flatnonzero(row == threshold)
        selected = np.concatenate([higher, tied[:k - len(higher)]])
        order = np.argsort(-row[selected], kind="stable")
        positions[row_number] = selected[order]
    return positions


def mean_user_profiles(history_counts, item_matrix) -> tuple[np.ndarray, np.ndarray]:
    """history_counts[u, i] — сколько раз пользователь u купил товар i до cutoff.

    Умножение на векторы товаров суммирует признаки всех покупок с учётом повторов.
    После деления на число покупок каждая координата профиля становится долей.
    """
    counts = np.asarray(history_counts.sum(axis=1)).ravel().astype(np.int64)
    profiles = (history_counts @ item_matrix).toarray().astype(np.float32, copy=False)
    np.divide(profiles, counts[:, None], out=profiles, where=counts[:, None] > 0)
    return profiles, counts


def recommend_top_k(
    profiles: np.ndarray | spmatrix | sparray,
    candidate_matrix,
    candidate_ids: np.ndarray,
    has_history: np.ndarray,
    fallback: list[str],
    *,
    k: int = 12,
    batch_size: int = 100,
    verbose: bool = True,
) -> np.ndarray:
    """Выдаёт топ-k в порядке строк profiles. Покупателям без истории — fallback."""
    if len(fallback) < k or candidate_matrix.shape[0] < k:
        raise ValueError("Для выдачи k рекомендаций нужны k кандидатов и k fallback-товаров.")
    if batch_size < 1 or len(has_history) != profiles.shape[0]:
        raise ValueError("Проверьте batch_size и число строк has_history.")

    recommendations = np.tile(np.asarray(fallback[:k], dtype=object), (profiles.shape[0], 1))
    warm_rows = np.flatnonzero(has_history)
    for start in range(0, len(warm_rows), batch_size):
        stop = min(start + batch_size, len(warm_rows))
        rows = warm_rows[start:stop]
        scores = cosine_similarity(profiles[rows], candidate_matrix)
        positions = top_k_positions(scores, k)
        recommendations[rows] = candidate_ids[positions]
        if verbose and (stop // 10_000 > start // 10_000 or stop == len(warm_rows)):
            print(f"Обработано {stop:,} из {len(warm_rows):,} покупателей с историей", flush=True)
    return recommendations
