"""Extracts habitats from images.

This module provides the HabitatsExtractor class, which is responsible
for identifying and extracting habitat regions using input image and mask
data.
"""

import logging
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

logger = logging.getLogger(__name__)

Criterion = Literal["calinski-harabasz", "silhouette", "davies-bouldin", "aic", "bic"]
VALID_CRITERIA = ("calinski-harabasz", "silhouette", "davies-bouldin", "aic", "bic")

class HabitatsExtractor:
    """Extractor for identifying distinct habitats from image.

    This class allows to specify number of habitats and clusterization algorithm
    used during extraction.
    """

    def execute(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        n_habitats: int | tuple[int, int],
        algorithm: Literal["kmeans", "gmm"],
        criterion: ( Literal["calinski-harabasz", "silhouette", "davies-bouldin", "aic", "bic"]| 
            list[Literal["calinski-harabasz", "silhouette", "davies-bouldin", "aic", "bic"]] | None) = None,
        random_state: int | None = None,
        **kwargs: dict[str, Any],
    ) -> np.ndarray:
        """Identifies habitats in image.

        Applies a specified clustering algorithm to the region of the input image
        defined by the provided mask. Partitions the masked pixels into the classes
        with classes number determined by scoring metric. Generates a mask for each
        resulting cluster.

        Args:
            image: Image array of feature values used for clustering.
            mask: Binary mask array indicating regions of interest to include in
                segmentation.
            n_habitats: Exact number of habitat clusters as an ``int``, or an
                inclusive ``(min_habitats, max_habitats)`` range when selecting
                opimal number of clusters automatically.
            algorithm: Clustering algorithm to fit, either ``"kmeans"`` or
                ``"gmm"``.
            criterion: Criterion used to select the optimal number of habitats when
                ``n_habitats`` is a range. Supports ``"calinski-harabasz"``,
                ``"silhouette"``, ``davies-bouldin``, ``"aic"`` and ``"bic"``. Criterions ``"aic"``
                and ``"bic"`` are supported for algorithm ``"gmm"`` only. Defaults
                to ``None``.

        Returns:
            np.ndarray: A numpy array with extracted habitats. Each habitat is
                identified by positive, integer value 1, 2, 3 and so on.
                Background is identifed by value 0.
        """
        if not isinstance(image, np.ndarray):
            raise TypeError(f"Image argument must be a numpy array, got {type(image)}.")

        if not isinstance(mask, np.ndarray):
            raise TypeError(f"Mask argument must be a numpy array, got {type(mask)}.")

        if not np.isin(mask, [0, 1]).all():
            unique = np.unique(mask)
            raise ValueError(
                f"Mask must not contain values other than 0 and 1. Found values {unique}."
            )

        if algorithm not in ("kmeans", "gmm"):
            raise ValueError(
                f"Supported algorithms are 'kmeans' and 'gmm' only, got {algorithm}."
            )

        criteria: list[str] | None
        if criterion is None:
            criteria = None
        
        elif isinstance(criterion, str):
            criteria = [criterion]
        
        elif isinstance(criterion, list):
            if len(criterion) == 0:
                raise ValueError("Criterion list cannot be empty.")
            criteria = list(dict.fromkeys(criterion))
        
        else:
            raise TypeError(
                f"Criterion must be a str, list[str], or None, got {type(criterion)}."
            )

        if criteria is not None:
            invalid = [c for c in criteria if c not in VALID_CRITERIA]
            if invalid:
                raise ValueError(
                    f"Supported criterions are {VALID_CRITERIA}, got {invalid}."
                )

            if algorithm == "kmeans" and any(c in ("aic", "bic") for c in criteria):
                raise ValueError(
                    "Criteria 'aic' and 'bic' are supported for 'gmm' algorithm only. "
                    "For 'kmeans' use 'calinski-harabasz', 'silhouette', or 'davies-bouldin'."
                )

        if not isinstance(n_habitats, (int, tuple)) or isinstance(n_habitats, bool):
            raise TypeError(
                f"Argument 'n_habitats' must be an integer or a tuple, got "
                f"{type(n_habitats)}"
            )

        if isinstance(n_habitats, int) and n_habitats <= 1:
            raise ValueError(
                f"Argument 'n_habitats' must be an integer greater than one "
                f"or a range of integers. Got {n_habitats} <= 1."
            )

        if isinstance(n_habitats, tuple):
            if n_habitats[0] <= 1:
                raise ValueError(
                    f"First element of range provided with 'n_habitats' must "
                    f"be greater than one. Got ({n_habitats[0]}, "
                    f"{n_habitats[1]}) where {n_habitats[0]} <= 1."
                )
            if n_habitats[0] >= n_habitats[1]:
                raise ValueError(
                    f"Range provided in 'n_habitats' must be non-empty. "
                    f"Second element must be greater than the first one. Got "
                    f"({n_habitats[0]}, {n_habitats[1]}) where "
                    f"{n_habitats[0]} >= {n_habitats[1]}."
                )

        if isinstance(n_habitats, tuple) and criteria is None:
            raise ValueError(
                "Criterion must be specified when 'n_habitats' is a range."
            )

        if isinstance(n_habitats, int) and criteria is not None:
            logger.warning(
                f"Criterion '{criteria}' will be ignored for 'n_habitats' "
                f"being a number and not a range."
            )

        self._check_image_and_mask_compatibility(image, mask)

        X = self._extract_image_features(image, mask)
        _, model = self._fit_model(
            X, n_habitats, algorithm, criteria, random_state, **kwargs
        )
        habitats = self._predict_habitats(X, model, mask)

        return habitats

    def _check_image_and_mask_compatibility(
        self, image: np.ndarray, mask: np.ndarray
    ) -> None:
        n = mask.ndim
        if not (image.ndim == mask.ndim or image.ndim == mask.ndim + 1):
            raise ValueError(
                f"Image must have either same dimensions as mask or one more"
                f", got image.ndim={image.ndim}, mask.ndim={mask.ndim}."
            )

        if image.shape[:n] != mask.shape:
            raise ValueError(
                f"Image leading dimensions have to match mask dimensions, got"
                f"mask.shape={mask.shape}, image.shape={image.shape}."
            )

    def _extract_image_features(
        self, image: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        n_features = image.shape[-1] if image.ndim > mask.ndim else 1
        roi = image[mask == 1]
        if roi.size == 0:
            raise ValueError("Mask does not contain any ROI pixels (mask == 1).")
        return roi.reshape(-1, n_features).astype(np.float64)

    def _fit_model(
        self,
        X: np.ndarray,
        n_habitats: int | tuple[int, int],
        algorithm: str,
        scoring: list[str] | None,
        random_state: int | None = None,
        **kwargs: Any, # noqa: ANN401
    ) -> tuple[int, KMeans | GaussianMixture]:

        if isinstance(n_habitats, int):
            model = self._build_model(algorithm, n_habitats, random_state, **kwargs)
            model.fit_predict(X)
            return n_habitats, model

        models: dict[int, KMeans | GaussianMixture] = {}
        rows: list[dict[str, int | float]] = []
        
        for k in range(n_habitats[0], n_habitats[1] + 1):
            logger.info(f"Fitting model with k={k}")
            model = self._build_model(algorithm, k, random_state, **kwargs)
            labels = model.fit_predict(X)

            row: dict[str, int | float] = {"k": k}
            for crit in scoring:
                row[crit] = self._score_model(model, crit, X, labels, random_state)

            rows.append(row)
            models[k] = model

        df = pd.DataFrame(rows)
        self.scores = df

        best_ks: list[int] = []
        for crit in scoring:
            lower_better = crit in ("aic", "bic", "davies-bouldin")
            best_idx = df[crit].idxmin() if lower_better else df[crit].idxmax()
            best_ks.append(int(df.loc[best_idx, "k"]))

        best_k = round(float(np.median(best_ks)))

        return best_k, models[best_k]

    def _predict_habitats(
        self, X: np.ndarray, model: KMeans | GaussianMixture, mask: np.ndarray
    ) -> np.ndarray:
        labels = getattr(model, "labels_", model.predict(X))
        habitats = np.zeros_like(mask, dtype=int)
        habitats[mask == 1] = labels + 1
        return habitats

    def _build_model(
        self,
        algorithm: str,
        k: int,
        random_state: int | None = None,
        **kwargs: dict[str, Any],
    ) -> KMeans | GaussianMixture:
        if algorithm == "kmeans":
            return KMeans(n_clusters=k, random_state=random_state, **kwargs)

        if algorithm == "gmm":
            return GaussianMixture(n_components=k, random_state=random_state, **kwargs)

    def _score_model(
        self,
        model: KMeans | GaussianMixture,
        scoring: str,
        X: np.ndarray,
        labels: np.ndarray,
        random_state: int | None = None,
    ) -> float:
        if scoring == "calinski-harabasz":
            return calinski_harabasz_score(X, labels)
        if scoring == "silhouette":
            return silhouette_score(
                X, labels, sample_size=min(len(X), 5000), random_state=random_state
            )
        if scoring == "aic":
            return model.aic(X)
        if scoring == "bic":
            return model.bic(X)
        if scoring == "davies-bouldin":
            return davies_bouldin_score(X, labels)
