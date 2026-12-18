from numpy.typing import ArrayLike
from sklearn.metrics.cluster import pair_confusion_matrix


def dice_score(labels_true: ArrayLike, labels_pred: ArrayLike) -> float:
    matrix = pair_confusion_matrix(labels_true, labels_pred) // 2
    _, fp, fn, tp = map(int, matrix.ravel())

    dice = 2 * tp / (2 * tp + fn + fp)
    return dice
