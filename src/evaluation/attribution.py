"""Разбор уже выданного топа по типу купленного пользователем товара."""

import numpy as np
import pandas as pd

from src.evaluation.holdout import K
from src.evaluation.metrics import average_precision_at_k


def attribute_hits(actual, history, recommendations, groups):
    """Делит цели на повторные и новые, сохраняя исходные позиции выдачи."""
    past = (history.groupby("customer_id")["article_id"]
            .agg(set).reindex(actual.index))
    repeated = [
        targets & past_items if isinstance(past_items, set) else set()
        for targets, past_items in zip(actual, past, strict=True)
    ]
    rows = []
    for group, mask in groups.items():
        positions = np.flatnonzero(mask)
        for model, predictions in recommendations.items():
            targets_by_type = [0, 0]
            hits_by_type = [0, 0]
            ap_by_type = [0.0, 0.0]
            ap_reference = 0.0
            for i in positions:
                targets = actual.iloc[i]
                repeats = repeated[i]
                targets_by_type[0] += len(repeats)
                targets_by_type[1] += len(targets - repeats)
                hits = 0
                ap_denominator = min(K, len(targets))
                for rank, item in enumerate(predictions[i][:K], start=1):
                    if item in targets:
                        hits += 1
                        target_type = 0 if item in repeats else 1
                        hits_by_type[target_type] += 1
                        ap_by_type[target_type] += hits / rank / ap_denominator
                ap_reference += average_precision_at_k(targets, predictions[i], K)
            assert np.isclose(sum(ap_by_type), ap_reference, atol=1e-12)
            for i, label in enumerate(("Повторный артикул", "Новый для покупателя")):
                n_targets = targets_by_type[i]
                rows.append(dict(
                    segment=group, model=model, target_type=label, n_users=len(positions),
                    n_targets=n_targets, hits=hits_by_type[i],
                    hit_share=hits_by_type[i] / n_targets if n_targets else np.nan,
                    map_contribution=ap_by_type[i] / len(positions) if len(positions) else np.nan,
                ))
    return pd.DataFrame(rows)
