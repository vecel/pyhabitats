# Prepare image for habitats extraction

This document walks you through preprocessing options provided by pyhabitats library. It covers overview of supported image preparation methods and practical examples of how to use them.

## ROI pixels modification
Four provided methods aim to modify values of pixels within a ROI. 
TODO - służą do ograniczenia wpływu bezwzględnych wartości na metrykę euklidesową

### Clipping
Clipping is a method for dealing with extreme pixel values. It can reduce impact of potential outliers on habitats extraction. Clipping replaces highest and/or lowest pixel values with their less extreme variants.

There are two modes supported: `value` and `quantile`.

#### Value mode
Value mode expects two maximum and minimum arguments data will be clipped to. Each value higher than maximum will be replaced with the maximum while each value less than minimum will be replaced with the minimum.
```python
processor = ImageProcessor()

image = processor.clip(
    image=image,  # assume we have it
    mask=mask,  # assume we have it
    clip_range=(20, 450),  # replaces pixels <20 with 20 and >450 with 450
    mode="value",  # apply value clipping
)
```

#### Quantile mode
While value mode requires you to provide pixel values range, you might want to determine it automatically. This is what quantile mode is for. It allows you to specify upper and lower quantiles to clip pixel values to. These quantiles are computed accross all values within a ROI (and current feature specified by index) and then applied to value clipping.
```python
image = processor.clip(
    image=image,  # assume we have it
    mask=mask,  # assume we have it
    clip_range=(0.01, 0.99),  # clip pixels with values in 1% lowest and 1% highest
    mode="quantile",  # tell the processor to treat `clip_range` as quantiles
)
```

By deafult clipping is applied to every image feature. You might want to limit it to certain features only (eg. if your image is built from T1 and T2 imaging sequences, you might want to perform clipping on T2 only). For that purpose use `index` argument. See [indexing]() for selecting features subset specification details. The example above applied to second feature only will look like this. 
```python
# clip values in second sequence only and leave first untouched
image = processor.clip(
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
processor = ImageProcessor()

image = processor.standardize(image=image, mask=mask)
```
As clipping, standardization accepts an `index` argument to specify which features should transformation be applied to. Visit [indexing]() for reference.

### Normalization
Normalization transforms pixels by scaling to a given range. Default target range is `[0, 1]`.
```python
processor = ImageProcessor()

image = processor.normalize(
    image=image,
    mask=mask,
    feature_range=(-1, 1),  # scale to range [-1, 1]
)
```

### Discretization

## Background modification
## Moving window features