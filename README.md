# Pyhabitats
Python library for habitat segmentation of medical images. 

[![Tests](https://img.shields.io/github/actions/workflow/status/vecel/pyhabitats/tests.yml?branch=main&label=tests)](https://github.com/vecel/pyhabitats/actions/workflows/tests.yml)

## Table of Contents

1. [Installation](#installation)
2. [Quickstart](#quickstart)
3. [Documentation](#documentation)
3. [Support](#support)

## Installation
The easiest way to install Pyhabitats from PyPI is using `uv`:
```bash
uv add pyhabitats
```

or `pip`:
```bash
pip install pyhabitats
```

## Quickstart
Follow the example below to create simple Pyhabitat's pipeline.

Import required modules and specify image and ROI mask locations.
```python
from pyhabitats import FeaturesExtractor, HabitatsExtractor, ImageLoader, ImageProcessor

image_path = "path_to_image"
mask_path = "path_to_ROI_mask"
```

Load files. Image and mask are stored as NumPy arrays.
```python
loader = ImageLoader()
image = loader.load_image(image_path)
mask = loader.load_image(mask_path, is_mask=True)
```

Prepare image for segmentation by applying moving window radiomic features. Visit [moving window features](https://vecel.github.io/pyhabitats/usage/preprocessing/#moving-window-features) documentation page for reference of supported features.
```python
processor = ImageProcessor()
prepared_image = processor.moving_window(image, mask, features=["firstorder_entropy"])
```

Perform segmentation on processed image. Set desired habitats number to three and algorithm to KMeans.
```python
habitats_extractor = HabitatsExtractor()
habitats = habitats_extractor.execute(
    prepared_image,
    mask,
    n_habitats=3,
    algorithm="kmeans",
    random_state=42,
)
```

Extract radiomic features from image with respect to found habitats. Note usage of `image` instead of `processed_image` here.
```python
features = FeaturesExtractor().execute(image, habitats)

print(features)
```

Output will look like this. Only five first columns are displayed.
```python
habitat_id PatientID ROI img_dim_x_init_img img_dim_y_init_img ...
0 1 numpy_array_2027_01_01_151954 label_1_lesion_1 155 240 ...
1 2 numpy_array_2027_01_01_152004 label_1_lesion_1 155 240 ...
2 3 numpy_array_2027_01_01_152017 label_1_lesion_1 155 240 ...
```

## Documentation
Check our [documentation](https://vecel.github.io/pyhabitats/) for extended feature reference and usage guide.

## Support
- **Documentation:** https://vecel.github.io/pyhabitats/
- **Issue tracker:** https://github.com/vecel/pyhabitats/issues
