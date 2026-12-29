Pyhabitats `ImageLoader` class is responsible for getting medical images and mask from disk. This class can also perform resampling to unified spacing.

## Image loading
When `image_path` points to a file, `ImageLoader` reads it using SimpleITK and returns its contents as a NumPy array (typically in (Z, Y, X) axis order for a 3D image). 

When `image_path` points to a directory, `ImageLoader` reads its files in sorted filename order and stacks pixel values along the last axis.

When `is_mask` is set to True, `image_path` must point to a file (not directory) with an image defining ROI. Mask should contain only zero and one values.

## Resampling
Use `target_spacing` argument to perform resampling on loaded image. This argument specifies desired spacing in (X, Y, Z) coordination system, which is different from SimpleITK's default (Z, Y, X). It interpolates newly created pixel intensities using SimpleITK library. Images are interpolated with `SimpleITK.sitkBSpline` while mask (when `is_mask` is True) is interpolated lineary with `SimpleITK.sitkLinear`. Defaults to None.

When `default_value` is set, its value will be used during interpolation for pixels outside of the image. Defaults to None, which corresponds to 0.0 value.

When `round_intensities` is set to True, interpolated values will be round to nearest integer value. Defaults to False.

## Examples
```python
>>>import numpy as np
>>> from pathlib import Path
>>> import SimpleITK as sitk

>>> # Sample image for demonstration purposes
>>> sample_2d = np.arange(24, dtype=np.uint8).reshape((4, 6))
>>> sample_image = sitk.GetImageFromArray(sample_2d)
>>> sample_image_path = Path(__file__).resolve().parent / "sample_2d_image.nii.gz"
>>> sample_2d
[[ 0  1  2  3  4  5]
 [ 6  7  8  9 10 11]
 [12 13 14 15 16 17]
 [18 19 20 21 22 23]]

>>> from pyhabitats import ImageLoader
>>> loader = ImageLoader()

>>> # Load image as is
>>> loader.load_image(sample_image_path)
[[ 0  1  2  3  4  5]
 [ 6  7  8  9 10 11]
 [12 13 14 15 16 17]
 [18 19 20 21 22 23]]

>>> # Load image with resampling, 3x2 pixel blocks from original 
>>> # image are converted into one pixel
>>> loader.load_image(sample_image_path, target_spacing=(3.0, 2.0))
[[ 3.1  6.1]
 [16.9 19.9]]

>>> # Round intensities
>>> loader.load_image(
...    sample_image_path, 
...    target_spacing=(3.0, 2.0), 
...    round_intensities=True)
[[ 3.  6.]
 [17. 20.]]
```