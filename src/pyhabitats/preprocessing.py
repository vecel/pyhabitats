from collections.abc import Callable

import numpy as np
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, StandardScaler


class ImageProcessor:
    def clip_to_mask(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        result = image.astype(np.float32)
        result[mask != 1] = 0
        return result

    def standardize(
        self, image: np.ndarray, mask: np.ndarray, index: int | list[int] | None = None
    ) -> np.ndarray:
        return self._apply_processing(
            image, mask, index, lambda feature: self._standardized_feature(feature)
        )

    def discretize(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        bins: int,
        index: int | list[int] | None = None,
    ) -> np.ndarray:
        return self._apply_processing(
            image, mask, index, lambda feature: self._binned_feature(feature, bins)
        )

    def normalize(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        range: tuple[int, int] = (0, 1),
        index: int | list[int] | None = None,
    ) -> np.ndarray:
        # add range checks
        return self._apply_processing(
            image, mask, index, lambda feature: self._normalized_feature(feature, range)
        )

    # add moving window

    def _apply_processing(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        index: int | list[int] | None,
        method: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        result = image.astype(np.float32)

        roi = result[mask == 1]

        if isinstance(index, int):
            index = [index]

        if index:
            if len(np.unique(index)) != len(index):
                return
            if np.min(index) < 0:
                return
            if np.max(index) >= roi.ndim:
                return

        if roi.ndim == 1:
            return method(image)

        if index is None:
            index = range(roi.ndim)

        roi[:, index] = method(roi[:, index])
        result[mask == 1] = roi

        return result

    def _standardized_feature(self, feature: np.ndarray) -> np.ndarray:
        scaler = StandardScaler()
        return scaler.fit_transform(feature)

    def _normalized_feature(
        self, feature: np.ndarray, range: tuple[int, int]
    ) -> np.ndarray:
        scaler = MinMaxScaler(feature_range=range)
        return scaler.fit_transform(feature)

    def _binned_feature(self, feature: np.ndarray, bins: int) -> np.ndarray:
        discretizer = KBinsDiscretizer(n_bins=bins, encode="ordinal", dtype=np.float32)
        return discretizer.fit_transform(feature)
