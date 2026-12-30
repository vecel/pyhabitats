# Image preprocessing

This document walks through preprocessing options provided by pyhabitats library. It covers overview of supported image preparation methods and practical examples of how to use them.

## ROI pixels modification
Four provided methods aim to modify values of pixels within a ROI. 

### Clipping
Clipping is a method for dealing with extreme pixel values. It can reduce impact of potential outliers on habitats extraction. Clipping replaces highest and/or lowest pixel values with their less extreme variants.

There are two modes supported: `value` and `quantile`.

#### Value mode
Value mode expects two maximum and minimum arguments data will be clipped to. Each value higher than maximum will be replaced with the maximum while each value less than minimum will be replaced with the minimum.
```python
processor.clip(
    image=image,
    mask=mask,
    clip_range=(20, 450),  # replaces pixels <20 with 20 and >450 with 450
    mode="value",  # apply value clipping
)
```

#### Quantile mode
While value mode requires you to provide pixel values range, you might want to determine it automatically. This is what quantile mode is for. It allows you to specify upper and lower quantiles to clip pixel values to. These quantiles are computed accross all values within a ROI (and current feature specified by index) and then applied to value clipping.
```python
processor.clip(
    image=image,
    mask=mask,
    clip_range=(0.01, 0.99),  # clip pixels with values in 1% lowest and 1% highest
    mode="quantile",  # tell the processor to treat `clip_range` as quantiles
)
```

By deafult clipping is applied to every image feature. You might want to limit it to certain features only (eg. if your image is built from T1 and T2 imaging sequences, you might want to perform clipping on T2 only). For that purpose use `index` argument. See [indexing]() for selecting features subset specification details. The example above applied to second feature only will look like this. 
```python
# clip values in second sequence only and leave first untouched
processor.clip(
    image=image,
    mask=mask,
    clip_range=(0.01, 0.99),
    mode="quantile",
    index=1,  # index=1 affects second feature as the first one is indexed with zero
)
```

### Standardization
Standardization transforms pixel values by subtracting their mean and scaling to unit variance. This method is sensitive for outliers. For more stable results you might first diagnose pixel values or clip them with quantile mode.
```python
processor.standardize(image=image, mask=mask)
```
As clipping, standardization accepts an `index` argument to specify which features should transformation be applied to. Visit [indexing]() for reference.

### Normalization
Normalization transforms pixels by scaling to a given range. Default target range is `[0, 1]`.
```python
processor.normalize(image=image, mask=mask, feature_range=(-1, 1))
```

### Discretization
You can discretize pixel values with `discretize` method. It packs within mask pixel intensities into specified number of `bins` from features specified with `index` argument. Computed bins replace original pixel intensities. Each feature is binned independently of others.
```python
processor.discretize(image, mask, bins=25)
```

## Background modification
Use `clip_to_mask` to set intensities of outside-mask pixels to zero. This is a convenient method, when you need only values from within a mask.

## Moving window features
TODO

# Examples
```python
>>> import numpy as np
>>> from pyhabitats import ImageProcessor

>>> image = np.array([
...     [0, 1, 2, 3],
...     [4, 5, 6, 7],
...     [8, 9, 10, 11],
...     [12, 13, 14, 15]
... ])
>>> mask = np.array([
...     [0, 0, 0, 0],
...     [0, 1, 1, 1],
...     [1, 1, 1, 1],
...     [1, 1, 1, 1]
... ])

>>> processor = ImageProcessor()

>>> processor.clip(image, mask, clip_range=(6, 10))
[[ 0.  1.  2.  3.]
 [ 4.  6.  6.  7.]
 [ 8.  9. 10. 10.]
 [10. 10. 10. 10.]]

>>> processor.clip(image, mask, clip_range=(0.2, 0.8), mode="quantile")
[[ 0.  1.  2.  3.]
 [ 4.  7.  7.  7.]
 [ 8.  9. 10. 11.]
 [12. 13. 13. 13.]]

>>> processor.standardize(image, mask)
[[ 0.          1.          2.          3.        ]
 [ 4.         -1.5811388  -1.264911   -0.94868326]
 [-0.6324555  -0.31622776  0.          0.31622776]
 [ 0.6324555   0.94868326  1.264911    1.5811388 ]]

>>> processor.normalize(image, mask)
[[0.         1.         2.         3.        ]
 [4.         0.         0.10000002 0.19999999]
 [0.3        0.40000004 0.5        0.6       ]
 [0.70000005 0.8000001  0.9        1.        ]]

>>> processor.discretize(image, mask, bins=5)
[[0. 1. 2. 3.]
 [4. 0. 0. 1.]
 [1. 2. 2. 3.]
 [3. 4. 4. 4.]]

>>> processor.clip_to_mask(image, mask)
[[ 0  0  0  0]
 [ 0  5  6  7]
 [ 8  9 10 11]
 [12 13 14 15]]
```