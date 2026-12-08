# Getting started

This document aims to introduce basic usage of pyhabitats library. It will make you familiar with its syntax and typical data pipeline through basic habitat analysis process of MRI scan.


## Prerequisites
TODO - install jupyter
TODO - get data
TODO - prepare structure
```
.
|-- data/
    |-- mri_T1.nii
    |-- mri_T1_mask.nii
|-- notebook.ipynb
```

## Step 0: Import libraries
Pyhabitats consists of four modules. Each module exposes one Python class only and is responsible for one of the following:

1. Loading data from disk
2. Image preprocessing
3. Performing clusterization to determine habitats
4. Extraction of radiomic features

Paste the following code to the first cell to import needed libraries. Here we import all mentioned classes from pyhabitats library, `os` module for path resolving and `numpy` to see results of each analysis step.
```python
import os
import numpy as np

from pyhabitats import ImageLoader, ImageProcessor, HabitatsExtractor, FeaturesExtractor
``` 

## Step 1: Load image and mask
Start by loading image and mask to computer's memory. Execute the following code.
```python
work_dir = os.getcwd()
image_path = f"{work_dir}/data/mri_T1.nii"
mask_path = f"{work_dir}/data/mri_T1_mask.nii"

loader = ImageLoader()
image = loader.load_image(image_path)
mask = loader.load_image(mask_path, is_mask=True)
```

First, we specify paths to image and mask. Then we instantiate an `ImageLoader` and we use it to load image and mask from `data/` directory. Note `is_mask=True` argument in the second method call. We have to tell the loader, that this image will contain ROI. As raw medical images can have non-uniform resolution, we can perform resampling at this stage to fix it. Check [loading images]() section for more details.

Verify pixel intensities within ROI mask.
```python
print("Pixel intensities within ROI:")
print(np.unique(image[mask == 1]))
```

## Step 2: Apply preprocessing
Pyhabitats supports various preprocessing methods such as standardization, normalization, disretization, intensity clipping and moving window features. For complete description visit [preprocessing]() section. To best prepare data for habitats extraction, you can apply as many preprocessing steps as you want. For this tutorial we will use standardization only.

Instantiate `ImageProcessor` and call standardization method. Processing is applied for ROI only. It will not affect pixels outside of it.
```python
processor = ImageProcessor()
image = processor.standardize(image, mask)
```

Verify intensities have changed.
```python
print("Pixel intensities within ROI after standardization:")
print(np.unique(image[mask == 1]))
```

## Step 3: Determine habitats
With data prepared we can proceed to habitats extraction. Select one from two clustering methods: KMeans and (GMM) Gaussian Mixture Model and evaluation metric: Calinski-Harabasz index, silhouette index, AIC and BIC for that purpose. These criterions help to automatically determine optimal number of habitats that will be extracted from image.

> AIC and BIC criterions are not supported for `kmeans` algorithm.

Copy the snippet below and run it.

```python
habitats_extractor = HabitatsExtractor()
habitats = habitats_extractor.execute(
    image=image,
    mask=mask,
    n_habitats=(2, 5),
    algorithm="kmeans",
    criterion="calinski-harabasz",
)
```

Here we tell the extractor to find optimal number of habitats in range from 2 to 5 (`n_habitats=(2,5)`). We use KMeans algorithm and the optimum is determined by Calinski-Harabasz index.

This method returns a mask where each habitat is assigned a positive integer while image background is set to zero.

Verify habitats number and by checking unique values of the habitats variable.
```python
print(f"Found {np.max(habitats)} habitats.")
print("Unique values of habitats mask (0 - background, 1,2,... - habitats):")
print(np.unique(habitats))
```

## Step 4: Extract features
Use `FeaturesExtractor` to compute radiomic features for each habitat. This class uses PySERA library underneath. You might want to check its [documentation](https://github.com/radiuma-com/PySERA) for configuration schema.
```python
features_extractor = FeaturesExtractor()
features = features_extractor.execute(image=image, mask=habitats)
```

You should see PySERA log messages appear in cell output. Note, that we pass `habitats` variable returned earlier from habitats extractor as a mask here. This way we say the extractor to compute features for each habitat we've found.

See data frame with extracted features.
```python
print("Computed radiomic features (rows - habitats, columns - features):")
print(features)
```
