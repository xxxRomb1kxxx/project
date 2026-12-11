"""Обучение ансамбля и выбор цены для каждого тестового диалога."""

import logging

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from core.modeling.evaluation import calibrate, choose_price, prepare_offers
from core.modeling.stacking import stack_features
from core.text.features import FeatureBuilder
from domain import NONE, BatchResult

LOGGER = logging.getLogger(__name__)


class PriceRanker:
    """Обучает модели на кандидатах и выбирает цены с учётом порогов."""

    def __init__(self):
        self.feature_builder = FeatureBuilder()

    def fit_predict(self, train_rows, validation_rows, test_rows):
        """Обучить ансамбль, подобрать пороги и вернуть тестовые предсказания."""
        train_end = len(train_rows)
        validation_end = train_end + len(validation_rows)
        candidates = self.feature_builder.build(
            train_rows + validation_rows + test_rows
        )
        groups = candidates.groups
        labels = candidates.labels
        train = np.flatnonzero(groups < train_end)
        validation = np.flatnonzero((groups >= train_end) & (groups < validation_end))
        test = np.flatnonzero(groups >= validation_end)

        if len(train) == 0 or len(np.unique(labels[train])) != 2:
            raise ValueError(
                "Для обучения нужны кандидаты, совпадающие с эталонной ценой, и кандидаты, которые с ней не совпадают"
            )

        logits = self._cross_validated_logits(candidates, train_rows, train)
        features = stack_features(candidates.numeric, logits, groups)
        holdout = np.r_[validation, test]
        if len(holdout) == 0:
            report = calibrate(validation_rows, [[] for _ in validation_rows])
            return BatchResult([NONE] * len(test_rows), report)

        probabilities = self._score_holdout(features, logits, labels, train, holdout)
        validation_probabilities = probabilities[: len(validation)]
        test_probabilities = probabilities[len(validation) :]
        validation_offers = prepare_offers(
            validation_rows,
            candidates.candidates,
            validation,
            groups[validation] - train_end,
            validation_probabilities,
        )
        report = calibrate(validation_rows, validation_offers)
        test_offers = prepare_offers(
            test_rows,
            candidates.candidates,
            test,
            groups[test] - validation_end,
            test_probabilities,
        )
        predictions = [
            choose_price(offers, report.thresholds[row["vertical"]])
            for row, offers in zip(test_rows, test_offers, strict=True)
        ]
        return BatchResult(predictions, report)

    @staticmethod
    def _cross_validated_logits(candidates, train_rows, train):
        """Получить вневыборочные оценки на обучении и оценки для остальных выборок."""
        labels = candidates.labels
        groups = candidates.groups
        # Строим словарь на обучающей выборке. Незнакомые признаки игнорируются.
        vectorizer = DictVectorizer(dtype=np.float32)
        vectorizer.fit(candidates.sparse[: len(train)])
        matrix = vectorizer.transform(candidates.sparse)
        candidates.sparse.clear()

        folds = group_training_folds(train_rows, groups[train], labels[train])
        logits = np.zeros((len(labels), 2), dtype=np.float32)
        for column, regularization in enumerate((0.17, 1.3)):
            logits[:, column] = linear_scores(
                matrix, labels, train, folds, regularization
            )
        del matrix

        return logits

    @staticmethod
    def _score_holdout(features, logits, labels, train, holdout):
        """Обучить модели бустинга и объединить их оценки с линейными."""
        tree_probabilities = []
        for l2, leaves in ((5, 23), (14, 12), (3, 38)):
            LOGGER.info(
                "Обучается модель градиентного бустинга с числом листьев %s", leaves
            )
            model = boosting_model(l2, leaves)
            model.fit(features[train], labels[train])
            tree_probabilities.append(model.predict_proba(features[holdout])[:, 1])

        return 0.90 * np.mean(tree_probabilities, axis=0) + 0.10 * expit(
            logits[holdout]
        ).mean(axis=1)


def boosting_model(l2, leaves):
    """Создать модель бустинга с заданной регуляризацией и числом листьев."""
    return HistGradientBoostingClassifier(
        max_iter=380,
        learning_rate=0.065,
        l2_regularization=l2,
        max_leaf_nodes=leaves,
        min_samples_leaf=25,
        early_stopping=False,
        random_state=0,
    )


def group_training_folds(rows, candidate_groups, labels):
    # Все строки одного диалога должны попасть в один фолд.
    """Разбить кандидатов на фолды, сохранив все строки каждого диалога вместе."""
    first_index_by_id = {}
    row_groups = np.array(
        [
            first_index_by_id.setdefault(row["chat_id"], index)
            for index, row in enumerate(rows)
        ]
    )
    chat_groups = row_groups[candidate_groups]
    if len(np.unique(chat_groups)) < 5:
        raise ValueError("Для обучения нужны кандидаты хотя бы из пяти разных диалогов")
    splitter = GroupKFold(n_splits=5)
    return list(splitter.split(candidate_groups, labels, chat_groups))


def linear_scores(matrix, labels, train, folds, regularization):
    """Обучить логистическую регрессию по фолдам и оценить остальные выборки."""
    scores = np.zeros(len(labels), dtype=np.float32)
    for fit_indices, fold_indices in folds:
        model = LogisticRegression(
            C=regularization, max_iter=150, solver="liblinear", random_state=0
        )
        model.fit(matrix[fit_indices], labels[fit_indices])
        scores[fold_indices] = model.decision_function(matrix[fold_indices])

    training_end = len(train)
    if training_end < len(labels):
        model = LogisticRegression(
            C=regularization, max_iter=170, solver="liblinear", random_state=0
        )
        model.fit(matrix[train], labels[train])
        scores[training_end:] = model.decision_function(matrix[training_end:])
    return scores
