Pyhabitats' `ImageLoader` class is responsible for getting medical images and mask from disk. This class can also perform resampling to unified spacing.

## Image loading
When `image_path` points to a file, `ImageLoader` reads it using SimpleITK and returns its contents as a NumPy array (typically in `(Z, Y, X)` axis order for a 3D image). 

When `image_path` points to a directory, `ImageLoader` reads its files in sorted filename order and stacks pixel values along the last axis.

When `is_mask` is set to True, `image_path` must point to a file (not directory) with an image defining ROI. Mask should contain only zero and one values.
## Resampling
TODO

## Examples
TODO