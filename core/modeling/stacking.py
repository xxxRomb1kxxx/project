"""Признаки на основе оценок кандидатов внутри одного диалога."""

import numpy as np
from scipy.special import expit


def stack_features(numeric_features, logits, groups):
    """Добавить оценки кандидатов и их положение среди оценок того же диалога."""
    relative = np.zeros((len(groups), 5 * logits.shape[1]), dtype=np.float32)
    boundaries = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(groups)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        for column, scores in enumerate(logits[start:stop].T):
            start_column = column * 5
            relative[start:stop, start_column : start_column + 5] = chat_score_features(
                scores
            )
    return np.hstack([numeric_features, logits, relative])


def chat_score_features(scores):
    """Собрать признаки относительно двух лучших оценок в диалоге."""
    ordered = np.sort(scores)
    best = ordered[-1]
    runner_up = ordered[-2] if len(scores) > 1 else -10
    width = len(scores)
    return np.column_stack(
        [
            np.repeat(best, width),
            scores - best,
            scores - runner_up,
            np.repeat(expit(scores).sum(), width),
            np.repeat(np.std(scores), width),
        ]
    )
