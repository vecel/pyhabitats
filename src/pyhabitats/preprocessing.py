import numpy as np


class ImageProcessor:
    def standardize(
        self, image: np.ndarray, mask: np.ndarray, index: int | list[int] | None = None
    ) -> np.ndarray:
        image = image.astype(dtype=np.float32)
        n_features = self._n_features(image, mask)

        if isinstance(index, int):
            index = [index]

        if index:
            if len(np.unique(index)) != len(index):
                return
            if np.min(index) < 0:
                return
            if np.max(index) >= n_features:
                return

        if n_features == 1:
            return self._standardized_feature(image)

        if index is None:
            index = range(n_features)

        for idx in index:
            image[..., idx] = self._standardized_feature(image[..., idx])
        return image

    def binarize(self) -> None:
        pass

    def normalize(self) -> None:
        pass

    # add moving window

    def _standardized_feature(self, feature: np.ndarray) -> np.ndarray:
        mean = np.mean(feature)
        std = np.std(feature)
        return (feature - mean) / std

    def _n_features(self, image: np.ndarray, mask: np.ndarray) -> int:
        return image.shape[-1] if image.ndim != mask.ndim else 1
