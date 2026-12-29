"""
Data sources and reference values are stored in ./data/ folder:
- IBSI repo: https://github.com/theibsi/data_sets
- Phantom image: https://raw.githubusercontent.com/theibsi/data_sets/master/ibsi_1_digital_phantom/nifti/image/phantom.nii.gz
- ROI mask: https://raw.githubusercontent.com/theibsi/data_sets/master/ibsi_1_digital_phantom/nifti/mask/mask.nii.gz
- Reference values: https://ibsi.readthedocs.io/en/latest/03_Image_features.html (arXiv:1612.07003)
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from pyhabitats.window_features import (
    ALL_WINDOW_FEATURES,
    compute_window_features_3d,
    precompute_ngtdm_diff,
)

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def ibsi_computed_and_reference() -> tuple[dict[str, float], dict[str, float]]:
    img_path = DATA_DIR / "phantom.nii.gz"
    mask_path = DATA_DIR / "mask.nii.gz"
    ref_path = DATA_DIR / "ibsi_ref_values.json"

    img = np.asarray(nib.load(img_path).dataobj, dtype=np.float32).transpose(2, 1, 0)
    mask = (np.asarray(nib.load(mask_path).dataobj) > 0).transpose(2, 1, 0)

    binned = np.where(mask, np.rint(img).astype(np.int32), 0)
    bins = int(binned.max())

    ngtdm_diff, ngtdm_valid = precompute_ngtdm_diff(binned, mask.astype(np.uint8))

    roi_coords = np.array([[0, 0, 0]], dtype=np.int32)
    feature_slots = np.arange(len(ALL_WINDOW_FEATURES), dtype=np.int32)

    feature_maps = compute_window_features_3d(
        padded_img=np.ascontiguousarray(img),
        padded_mask=np.ascontiguousarray(mask),
        padded_binned=np.ascontiguousarray(binned),
        padded_ngtdm_diff=np.ascontiguousarray(ngtdm_diff),
        padded_ngtdm_valid=np.ascontiguousarray(ngtdm_valid),
        roi_coords=roi_coords,
        out_shape=(1, 1, 1),
        window_shape=img.shape,
        bins=bins,
        n_dirs=13,
        feature_slots=feature_slots,
        need_fo=True,
        need_fo_vals=True,
        need_fo_entropy=True,
        need_glcm=True,
        need_glrlm=True,
        need_glszm=True,
        need_ngtdm=True,
    )

    computed = {
        name: float(feature_maps[0, 0, 0, idx])
        for idx, name in enumerate(ALL_WINDOW_FEATURES)
    }
    reference = json.loads(ref_path.read_text(encoding="utf-8"))
    return computed, reference


@pytest.mark.parametrize("feature_name", ALL_WINDOW_FEATURES)
def test_feature_matches_ibsi_digital_phantom(
    feature_name: str,
    ibsi_computed_and_reference: tuple[dict[str, float], dict[str, float]],
) -> None:
    computed, reference = ibsi_computed_and_reference
    val = computed[feature_name]
    ref = reference[feature_name]

    assert val == pytest.approx(ref, rel=1e-2, abs=1e-3), (
        f"{feature_name}: obliczono={val:.6f}, IBSI ref={ref}"
    )