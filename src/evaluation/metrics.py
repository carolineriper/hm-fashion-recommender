"""Метрики рекомендаций для ранжированного списка с положительным k."""

from collections.abc import Iterable, Sequence

import math

def recall_at_k(actual: set[str], recommended: Sequence[str], k: int = 12) -> float:
    """Доля купленных артикулов, попавших в первые k рекомендаций."""
    if not actual:
        return 0.0

    hits = len(actual & set(recommended[:k]))
    return hits / len(actual)


def average_precision_at_k(actual: set[str], recommended: Sequence[str], k: int = 12) -> float:
    """AP одного покупателя. MAP — среднее AP по покупателям."""
    if not actual:
        return 0.0

    remaining = actual.copy()
    hits = 0
    precision_sum = 0.0
    for rank, article_id in enumerate(recommended[:k], start=1):
        if article_id in remaining: # важно, чтобы наша i-тая рекомендация была в целом (а не только на i-ом месте) у пользователя
            remaining.remove(article_id) # Удаляем товар из оставшихся релевантных, чтобы повторная рекомендация не засчиталась как новое попадание.
            hits += 1
            precision_sum += hits/rank


    return precision_sum / min(len(actual), k)


def ndcg_at_k(actual: set[str], recommended: Sequence[str], k: int = 12) -> float:
    """Отношение набранного веса попаданий (DCG) к идеальному (IDCG)."""
    if not actual:
        return 0.0

    remaining = actual.copy()
    dcg = 0.0
    for rank, article_id in enumerate(recommended[:k], start=1):
        if article_id in remaining:
            dcg += 1 / math.log2(rank + 1)
            remaining.remove(article_id) # Удаляем товар из оставшихся релевантных, чтобы повторная рекомендация не засчиталась как новое попадание.

    ideal_hits = min(len(actual), k)
    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )
    return dcg / idcg


def catalog_coverage_at_k(
    recommendations: Iterable[Sequence[str]], catalog: set[str], k: int = 12
) -> float:
    """Доля артикулов каталога, показанных хотя бы одному покупателю."""
    if not catalog:
        return 0.0

    shown = set()
    for ranked_list in recommendations:
        shown.update(ranked_list[:k])
    return len(shown & catalog) / len(catalog)
