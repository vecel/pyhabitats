import numpy as np


class ImageProcessor:
    def __init__(self, image: np.ndarray, mask: np.ndarray) -> None:
        self.image = image
        self.mask = mask

    def standardize(self) -> None:
        pass

    def binarize(self) -> None:
        pass

    def normalize(self) -> None:
        pass

    # add moving window
