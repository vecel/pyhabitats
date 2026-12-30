This document describes habitats extraction process - the main feature of pyhabitats library. Page provides details and advanced reference for its configuration.

## Overview
HabitatsExtractor's execute method operates on two objects, an image and a mask being NumPy arrays. They are typically provided by `ImageLoader` and optional `ImageProcessor`. The `n_habitats` argument tells the extractor, how many habitat regions to find. Argument `algorithm` specifies clusterization algorithm used. There are two algorithms supported: `"kmeans"` and `"gmm"`.

Example below ilustrates typical initialization and usage. The result of execute method is a mask, where each found habitat is assigned a positive integer while background is identified with zeros.
```python
from pyhabitats import HabitatsExtractor

extractor = HabitatsExtractor()
habitats = extractor.execute(image, mask, n_habitats, algorithm)  # required arguments
```

## Habitats number
You can select from two methods: fixed habitats number or automatically determined. When automatic method is used, habitats number is chosen based on criterion metric. There are four such metrics implemented: `calinski-harabasz`, `silhouette`, `aic` and `bic`. 

> Important: Medical expertise is preffered over automatic clusters number determination. Optimizing metric does not guarantee best results - it guarantess results giving the best metric value. Provide explicit expected number of habitats if you know this value in advance. Automatic segmentation of medical images tends to find more clusters than there actually are.

When `n_habitats` is a number, it will indicate how many habitats should be found. This configuration does not require `criterion` argument. 

```python
extractor.execute(image, mask, n_habitats=3, algorithm="kmeans")
```

When `n_habitats` is a tuple, pyhabitats will treat it as a range to search for optimal number of habitats. This argument must be a valid range with second element greater than first and first greater than one. Provided range is inclusive. In this case `criterion` argument must be specified. After execution extractor will store metric scores for each checked number. Their values are available in `scores` property of HabitatsExtractor instance.

```python
extractor.execute(
    image, mask, n_habitats=(2, 4), algorithm="kmeans", criterion="silhouette"
)
```

## Reproducibility
Pyhabitats allow experiments reproducibility by specifying random state. When `random_state` argument is used, the underlying clusterization algorithms random seed will be set to its value.

```python
extractor.execute(image, mask, n_habitats=3, algorithm="kmeans", random_state=42)
```

## Algorithms configuration
You can override default hyperparameters of used clusterization algorithm with `kwargs`. Refer to [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) and [Gaussian Mixtures](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html) documentation pages from [scikit-learn](https://scikit-learn.org/stable/index.html) package for hyperparameters specification.

## Examples 
```python
>>> import numpy as np
>>> from pyhabitats import HabitatsExtractor

>>> image = np.array([
        [12, 24, 36, 48, 60],
        [24, 48, 72, 96, 120],
        [36, 72, 128, 160, 144],
        [48, 96, 160, 200, 168],
        [60, 120, 144, 168, 180],
    ])
>>> mask = np.array([
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 0],
        [0, 0, 1, 1, 0],
    ])
>>> extractor = HabitatsExtractor()

>>> # Fixed n_habitats
>>> extractor.execute(image, mask, n_habitats=3, algorithm="kmeans", random_state=42)
[[0 0 0 0 0]
 [0 1 1 3 3]
 [1 1 3 2 3]
 [1 3 2 2 0]
 [0 0 3 2 0]]

>>> # n_habitats being a tuple
>>> extractor.execute(image, mask, n_habitats=(2, 4), algorithm="kmeans", criterion="silhouette",  random_state=42)
[[0 0 0 0 0]
 [0 1 1 1 2]
 [1 1 2 2 2]
 [1 1 2 2 0]
 [0 0 2 2 0]]

>>> extractor.scores
   k  silhouette
0  2    0.636932
1  4    0.559384
2  3    0.500501

>>> # additional keyword arguments
>>> extractor.execute(image, mask, n_habitats=3, algorithm="kmeans", random_state=42, tol=0.01, max_iter=25)
[[0 0 0 0 0]
 [0 1 1 3 3]
 [1 1 3 2 3]
 [1 3 2 2 0]
 [0 0 3 2 0]]
```