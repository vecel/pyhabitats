import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def imports():
    import base64
    import io
    import os
    import tempfile

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import SimpleITK as sitk
    from PIL import Image
    from sklearn.metrics import (
        calinski_harabasz_score,
        davies_bouldin_score,
        silhouette_score,
    )
    from sklearn.mixture import GaussianMixture

    from pyhabitats.features_extractor import FeaturesExtractor
    from pyhabitats.habitats_extractor import HabitatsExtractor
    from pyhabitats.image_loader import ImageLoader
    from pyhabitats.preprocessing import ImageProcessor

    return (
        FeaturesExtractor,
        GaussianMixture,
        HabitatsExtractor,
        Image,
        ImageLoader,
        ImageProcessor,
        base64,
        calinski_harabasz_score,
        davies_bouldin_score,
        io,
        mo,
        np,
        os,
        pd,
        plt,
        silhouette_score,
        sitk,
        tempfile,
    )


@app.cell
def feature_hierarchy():
    """Hierarchiczna struktura cech radiomicznych dla PySERA."""
    FEATURE_GROUPS = {
        "Intensity & Statistics": {
            "firstorder": ("First-Order Statistics", "stat"),
            "ivh": ("Intensity Volume Histogram (IVH)", "ivh"),
            "local_intensity": ("Local Intensity", "local"),
        },
        "Morphology & Shape": {
            "shape": ("Morphology / Shape", "morph"),
            "moment_invariants": ("Moment Invariants", "mi"),
        },
        "Texture Matrices": {
            "glcm": ("GLCM (Co-occurrence)", "glcm"),
            "glrlm": ("GLRLM (Run Length)", "glrlm"),
            "glszm": ("GLSZM (Size Zone)", "glszm"),
            "gldm": ("GLDM / NGLDM (Dependence)", "ngldm"),
            "ngtdm": ("NGTDM (Neighbouring Tone)", "ngtdm"),
            "gldzm": ("GLDZM (Distance Zone)", "gldzm"),
        },
        "Diagnostics": {
            "diagnostics": ("Diagnostics & Metadata", "diag"),
        },
    }
    return (FEATURE_GROUPS,)


@app.cell
def ui_stage_1_loading(mo):
    image_upload = mo.ui.file(
        multiple=True, kind="area", label="1. Upload images (NIfTI / NRRD / DICOM)"
    )
    mask_upload = mo.ui.file(
        multiple=False, kind="area", label="2. Upload ROI mask"
    )

    enable_resampling = mo.ui.switch(
        value=False, label="Enable resampling (target spacing)"
    )
    spacing_x = mo.ui.number(
        value=1.0, start=0.01, stop=50.0, step=0.1, label="Spacing X (mm)"
    )
    spacing_y = mo.ui.number(
        value=1.0, start=0.01, stop=50.0, step=0.1, label="Spacing Y (mm)"
    )
    spacing_z = mo.ui.number(
        value=1.0,
        start=0.01,
        stop=50.0,
        step=0.1,
        label="Spacing Z (mm, ignored for 2D)",
    )
    round_intensities = mo.ui.checkbox(
        value=False, label="Round intensities (recommended for CT)"
    )
    use_custom_default_val = mo.ui.checkbox(
        value=False, label="Custom padding value (default: image min)"
    )
    default_value = mo.ui.number(value=-1024.0, step=1.0, label="Padding value")

    def upload_status():
        if not image_upload.value and not mask_upload.value:
            return mo.callout(
                mo.md("*Waiting for files to be uploaded...*"),
                kind="neutral",
            )

        content = []
        if image_upload.value:
            names = "\n".join([f"- `{f.name}`" for f in image_upload.value])
            content.append(f"**Uploaded Images ({len(image_upload.value)}):**\n{names}")

        if mask_upload.value:
            content.append(f"**Uploaded Mask:**\n- `{mask_upload.value[0].name}`")

        kind = "success" if (image_upload.value and mask_upload.value) else "warn"
        return mo.callout(mo.md("\n\n".join(content)), kind=kind)

    return (
        default_value,
        enable_resampling,
        image_upload,
        mask_upload,
        round_intensities,
        spacing_x,
        spacing_y,
        spacing_z,
        upload_status,
        use_custom_default_val,
    )


@app.cell
def ui_sequence_selection(image_upload, mo):
    uploaded_names = [f.name for f in image_upload.value] if image_upload.value else []
    selected_sequences = mo.ui.multiselect(
        options=uploaded_names,
        value=uploaded_names,
        label="Active sequences (uncheck to ignore before loading):",
    )
    return (selected_sequences,)


@app.cell
def ui_stage_2_preprocessing(ImageProcessor, mo, selected_sequences):
    enable_clip = mo.ui.switch(value=False, label="Enable intensity clipping")
    clip_mode = mo.ui.radio(
        options=["quantile", "value"],
        value="quantile",
        inline=True,
        label="Clip mode:",
    )
    clip_min = mo.ui.number(value=0.01, step=0.01, label="Clip min")
    clip_max = mo.ui.number(value=0.99, step=0.01, label="Clip max")

    scaling_method = mo.ui.dropdown(
        options=[
            "None",
            "Standardize (Z-score)",
            "Normalize (Min-Max)",
            "Discretize (Bins)",
        ],
        value="None",
        label="Pre-window scaling / discretization:",
    )
    norm_min = mo.ui.number(value=0.0, step=0.1, label="Normalize min")
    norm_max = mo.ui.number(value=1.0, step=0.1, label="Normalize max")
    discretize_bins = mo.ui.number(
        value=32, start=2, stop=256, step=1, label="Discretization bins"
    )

    enable_mw = mo.ui.switch(
        value=False,
        label="Enable Moving Window feature maps (appends texture maps to raw intensities)",
    )
    seq_opts = list(selected_sequences.value) if selected_sequences.value else []
    mw_channels = mo.ui.multiselect(
        options=seq_opts,
        value=seq_opts,
        label="Sequences for moving window (index):",
    )
    mw_window_size = mo.ui.dropdown(
        options=[3, 5, 7, 9],
        value=3,
        label="Window size (odd integer):",
    )
    mw_bins = mo.ui.number(
        value=16, start=2, stop=256, step=1, label="Bins (discretization for texture):"
    )
    mw_features = mo.ui.multiselect(
        options=sorted(ImageProcessor.SUPPORTED_WINDOW_FEATURES),
        value=["firstorder_median", "firstorder_entropy"],
        label="Moving window features (19 available):",
    )

    standardize_after_mw = mo.ui.checkbox(
        value=True,
        label="Standardize all features (Z-score) after moving window / before PCA & clustering",
    )

    enable_clip_to_mask = mo.ui.checkbox(
        value=False, label="Zero out voxels outside ROI (clip_to_mask)"
    )

    dim_reduction_method = mo.ui.radio(
        options=["None", "PCA"],
        value="None",
        inline=True,
        label="Dimensionality reduction (before clustering):",
    )
    pca_mode = mo.ui.radio(
        options=["Fixed components", "Explained variance"],
        value="Fixed components",
        inline=True,
        label="PCA target:",
    )
    pca_n_components = mo.ui.number(
        value=3, start=2, stop=20, step=1, label="n_components (int):"
    )
    pca_variance = mo.ui.number(
        value=0.95, start=0.1, stop=0.99, step=0.05, label="Variance ratio (0.1 - 0.99):"
    )

    run_prep_button = mo.ui.run_button(
        label="1. Run Loading, Preprocessing & PCA", kind="success"
    )

    return (
        clip_max,
        clip_min,
        clip_mode,
        dim_reduction_method,
        discretize_bins,
        enable_clip,
        enable_clip_to_mask,
        enable_mw,
        mw_bins,
        mw_channels,
        mw_features,
        mw_window_size,
        norm_max,
        norm_min,
        pca_mode,
        pca_n_components,
        pca_variance,
        run_prep_button,
        scaling_method,
        standardize_after_mw,
    )


@app.cell
def ui_stage_3_clustering(mo):
    algorithm = mo.ui.dropdown(
        options=["kmeans", "gmm"], value="kmeans", label="Clustering algorithm:"
    )

    selection_mode = mo.ui.radio(
        options=["Fixed", "Auto (range)"],
        value="Fixed",
        inline=True,
        label="Habitats selection:",
    )

    habitats_number = mo.ui.number(
        value=2, start=2, stop=10, step=1, label="Number of habitats:"
    )

    habitats_range = mo.ui.range_slider(
        start=2, stop=10, step=1, value=[2, 5], label="Habitats range (min, max):"
    )

    use_random_state = mo.ui.checkbox(
        value=True, label="Fix random seed (reproducibility)"
    )
    random_state = mo.ui.number(
        value=42, start=0, stop=99999, step=1, label="Random state"
    )

    max_iter = mo.ui.number(value=300, start=10, stop=2000, step=10, label="max_iter")
    n_init = mo.ui.number(value=10, start=1, stop=50, step=1, label="n_init")
    gmm_covariance = mo.ui.dropdown(
        options=["full", "tied", "diag", "spherical"],
        value="full",
        label="GMM covariance_type:",
    )

    run_cluster_button = mo.ui.run_button(
        label="2. Run Habitat Clustering", kind="success"
    )

    return (
        algorithm,
        gmm_covariance,
        habitats_number,
        habitats_range,
        max_iter,
        n_init,
        random_state,
        run_cluster_button,
        selection_mode,
        use_random_state,
    )


@app.cell
def criterion_ui(algorithm, mo):
    if algorithm.value == "gmm":
        options = ["calinski-harabasz", "silhouette", "davies-bouldin", "aic", "bic"]
        default_val = ["silhouette", "bic"]
    else:
        options = ["calinski-harabasz", "silhouette", "davies-bouldin"]
        default_val = ["silhouette", "calinski-harabasz", "davies-bouldin"]

    criterion = mo.ui.multiselect(
        options=options,
        value=default_val,
        label="Scoring criteria (median k is selected):",
    )
    return (criterion,)


@app.cell
def ui_stage_4_features(FEATURE_GROUPS, mo):
    feature_categories = mo.ui.multiselect(
        options=list(FEATURE_GROUPS.keys()),
        value=["Intensity & Statistics", "Morphology & Shape"],
        label="Select feature categories (whole sections):",
    )

    sub_intensity = mo.ui.multiselect(
        options={v[0]: k for k, v in FEATURE_GROUPS["Intensity & Statistics"].items()},
        value=[v[0] for v in FEATURE_GROUPS["Intensity & Statistics"].values()],
        label="Intensity & Statistics subgroups:",
    )
    sub_morphology = mo.ui.multiselect(
        options={v[0]: k for k, v in FEATURE_GROUPS["Morphology & Shape"].items()},
        value=[v[0] for v in FEATURE_GROUPS["Morphology & Shape"].values()],
        label="Morphology & Shape subgroups:",
    )
    sub_texture = mo.ui.multiselect(
        options={v[0]: k for k, v in FEATURE_GROUPS["Texture Matrices"].items()},
        value=[v[0] for v in FEATURE_GROUPS["Texture Matrices"].values()],
        label="Texture Matrices subgroups:",
    )
    sub_diag = mo.ui.multiselect(
        options={v[0]: k for k, v in FEATURE_GROUPS["Diagnostics"].items()},
        value=[v[0] for v in FEATURE_GROUPS["Diagnostics"].values()],
        label="Diagnostics subgroups:",
    )

    sera_extraction_mode = mo.ui.dropdown(
        options=["handcrafted_feature", "deep_feature"],
        value="handcrafted_feature",
        label="extraction_mode:",
    )
    sera_dl_model = mo.ui.dropdown(
        options=["resnet50", "vgg16", "densenet121"],
        value="resnet50",
        label="deep_learning_model:",
    )
    sera_dimensions = mo.ui.multiselect(
        options=["1st", "2D", "2_5D", "3D"],
        value=["1st", "2D", "2_5D", "3D"],
        label="dimensions:",
    )
    sera_bin_size = mo.ui.number(
        value=25, start=2, stop=256, step=1, label="bin_size (discretization bins):"
    )
    sera_min_roi_volume = mo.ui.number(
        value=10, start=1, stop=10000, step=1, label="min_roi_volume (voxels):"
    )
    sera_feature_value_mode = mo.ui.dropdown(
        options=["REAL_VALUE", "APPROXIMATE_VALUE"],
        value="REAL_VALUE",
        label="feature_value_mode:",
    )
    sera_roi_selection_mode = mo.ui.dropdown(
        options=["per_img", "per_region"],
        value="per_img",
        label="roi_selection_mode:",
    )
    sera_roi_num = mo.ui.number(
        value=10, start=1, stop=1000, step=1, label="roi_num:"
    )
    sera_apply_preprocessing = mo.ui.checkbox(
        value=False, label="apply_preprocessing (round mask values)"
    )
    sera_aggregation_lesion = mo.ui.checkbox(
        value=False, label="aggregation_lesion (lesion-level aggregation)"
    )
    sera_enable_parallelism = mo.ui.checkbox(
        value=True, label="enable_parallelism"
    )
    sera_num_workers = mo.ui.text(
        value="auto", label="num_workers ('auto' or int):"
    )

    run_features_button = mo.ui.run_button(
        label="3. Extract Radiomic Features (PySERA)", kind="success"
    )

    return (
        feature_categories,
        run_features_button,
        sera_aggregation_lesion,
        sera_apply_preprocessing,
        sera_bin_size,
        sera_dimensions,
        sera_dl_model,
        sera_enable_parallelism,
        sera_extraction_mode,
        sera_feature_value_mode,
        sera_min_roi_volume,
        sera_num_workers,
        sera_roi_num,
        sera_roi_selection_mode,
        sub_diag,
        sub_intensity,
        sub_morphology,
        sub_texture,
    )


@app.cell
def layout_app(
    algorithm,
    clip_max,
    clip_min,
    clip_mode,
    cluster_metrics_view,
    cluster_viewer_view,
    criterion,
    default_value,
    dim_reduction_method,
    discretize_bins,
    enable_clip,
    enable_clip_to_mask,
    enable_mw,
    enable_resampling,
    feature_categories,
    features_view,
    get_active_tab,
    gmm_covariance,
    habitats_number,
    habitats_range,
    image_upload,
    mask_upload,
    max_iter,
    mo,
    mw_bins,
    mw_channels,
    mw_features,
    mw_window_size,
    n_init,
    norm_max,
    norm_min,
    pca_mode,
    pca_n_components,
    pca_scatter_view,
    pca_slice_view,
    pca_variance,
    random_state,
    round_intensities,
    run_cluster_button,
    run_features_button,
    run_prep_button,
    scaling_method,
    selected_sequences,
    selection_mode,
    sera_aggregation_lesion,
    sera_apply_preprocessing,
    sera_bin_size,
    sera_dimensions,
    sera_dl_model,
    sera_enable_parallelism,
    sera_extraction_mode,
    sera_feature_value_mode,
    sera_min_roi_volume,
    sera_num_workers,
    sera_roi_num,
    sera_roi_selection_mode,
    set_active_tab,
    spacing_x,
    spacing_y,
    spacing_z,
    stage_1_status,
    stage_2_status,
    stage_3_status,
    standardize_after_mw,
    sub_diag,
    sub_intensity,
    sub_morphology,
    sub_texture,
    upload_status,
    use_custom_default_val,
    use_random_state,
):
    _resampling_controls = (
        mo.vstack([
            mo.hstack([spacing_x, spacing_y, spacing_z], justify="start"),
            mo.hstack([round_intensities, use_custom_default_val], justify="start"),
            default_value if use_custom_default_val.value else mo.md(""),
        ])
        if enable_resampling.value
        else mo.md("*Original image spacing will be preserved.*")
    )

    tab_1 = mo.vstack([
        mo.md("### Upload Medical Images & ROI Mask"),
        mo.hstack([image_upload, mask_upload], widths="equal"),
        selected_sequences if image_upload.value else mo.md(""),
        mo.accordion({
            "Resampling Options (ImageLoader)": mo.vstack([
                enable_resampling,
                _resampling_controls,
            ])
        }),
    ])

    _clip_ui = (
        mo.vstack([clip_mode, mo.hstack([clip_min, clip_max], justify="start")])
        if enable_clip.value
        else mo.md("")
    )

    if scaling_method.value == "Normalize (Min-Max)":
        _scale_ui = mo.hstack([norm_min, norm_max], justify="start")
    elif scaling_method.value == "Discretize (Bins)":
        _scale_ui = discretize_bins
    else:
        _scale_ui = mo.md("")

    _mw_ui = (
        mo.vstack([
            mw_channels,
            mo.hstack([mw_window_size, mw_bins], justify="start"),
            mw_features,
        ])
        if enable_mw.value
        else mo.md("")
    )

    _pca_ui = (
        mo.vstack([
            pca_mode,
            pca_n_components
            if pca_mode.value == "Fixed components"
            else pca_variance,
        ])
        if dim_reduction_method.value == "PCA"
        else mo.md("")
    )

    tab_2 = mo.vstack([
        mo.md("### Image Preprocessing & Dimensionality Reduction (`ImageProcessor`)"),
        mo.md(
            "*Applied sequentially inside the ROI. Run Stage 1 to inspect PCA before clustering.*"
        ),
        enable_clip,
        _clip_ui,
        mo.md("---"),
        scaling_method,
        _scale_ui,
        mo.md("---"),
        enable_mw,
        _mw_ui,
        mo.md("---"),
        standardize_after_mw,
        enable_clip_to_mask,
        mo.md("---"),
        dim_reduction_method,
        _pca_ui,
        mo.md("---"),
        mo.hstack([run_prep_button], justify="start"),
        *[
            x
            for x in [stage_1_status, pca_scatter_view, pca_slice_view]
            if x is not None
        ],
    ])

    if selection_mode.value == "Fixed":
        _hab_controls = mo.hstack([algorithm, habitats_number], justify="start")
    else:
        _hab_controls = mo.vstack([
            mo.hstack([algorithm, habitats_range], justify="start"),
            criterion,
        ])

    _adv_model_controls = [max_iter, n_init]
    if algorithm.value == "gmm":
        _adv_model_controls.append(gmm_covariance)

    _adv_note = (
        ""
        if selection_mode.value == "Fixed"
        else "*Note: Advanced model kwargs (`max_iter`, `n_init`, `covariance_type`) are applied in `Fixed` mode.*"
    )

    tab_3 = mo.vstack([
        mo.md("### Habitat Clustering (`HabitatsExtractor`)"),
        selection_mode,
        _hab_controls,
        mo.hstack(
            [use_random_state, random_state if use_random_state.value else mo.md("")],
            justify="start",
        ),
        mo.accordion({
            "Advanced Model Parameters": mo.vstack([
                mo.hstack(_adv_model_controls, justify="start"),
                mo.md(_adv_note),
            ])
        }),
        mo.md("---"),
        mo.hstack([run_cluster_button], justify="start"),
        *[
            x
            for x in [stage_2_status, cluster_viewer_view, cluster_metrics_view]
            if x is not None
        ],
    ])

    _cat_widget_map = {
        "Intensity & Statistics": sub_intensity,
        "Morphology & Shape": sub_morphology,
        "Texture Matrices": sub_texture,
        "Diagnostics": sub_diag,
    }

    _active_subgroups = []
    _accordion_items = {}
    for _cat in feature_categories.value:
        _w = _cat_widget_map[_cat]
        _active_subgroups.extend(_w.value)
        _accordion_items[f"Customize '{_cat}' ({len(_w.value)} selected)"] = _w

    _summary_text = (
        f"**Active feature subgroups ({len(_active_subgroups)}):** "
        + ", ".join(f"`{x}`" for x in _active_subgroups)
        if _active_subgroups
        else "**No feature subgroups selected** (all available categories will be extracted by default)."
    )

    _handcrafted_ui = (
        mo.vstack([
            feature_categories,
            mo.accordion(_accordion_items) if _accordion_items else mo.md(""),
            mo.callout(mo.md(_summary_text), kind="info"),
        ])
        if sera_extraction_mode.value == "handcrafted_feature"
        else mo.hstack([sera_dl_model], justify="start")
    )

    _sera_hyperparams_ui = mo.vstack([
        mo.hstack(
            [sera_dimensions, sera_bin_size, sera_min_roi_volume]
            if sera_extraction_mode.value == "handcrafted_feature"
            else [sera_min_roi_volume],
            justify="start",
        ),
        mo.hstack(
            [sera_feature_value_mode, sera_roi_selection_mode, sera_roi_num],
            justify="start",
        ),
        mo.hstack(
            [sera_apply_preprocessing, sera_aggregation_lesion], justify="start"
        ),
        mo.hstack([sera_enable_parallelism, sera_num_workers], justify="start"),
    ])

    tab_4 = mo.vstack([
        mo.md("### Radiomic Feature Extraction (`PySERA`)"),
        sera_extraction_mode,
        _handcrafted_ui,
        mo.accordion({
            "PySERA Hyperparameters (process_batch)": _sera_hyperparams_ui
        }),
        mo.md("---"),
        mo.hstack([run_features_button], justify="start"),
        *[x for x in [stage_3_status, features_view] if x is not None],
    ])

    tabs = mo.ui.tabs(
        {
            "1. Data & Loading": tab_1,
            "2. Preprocessing & PCA": tab_2,
            "3. Clustering": tab_3,
            "4. Radiomic Features": tab_4,
        },
        value=get_active_tab(),
        on_change=set_active_tab,
    )

    mo.output.replace(
        mo.vstack([
            mo.md("# PyHabitats Analysis Workbench"),
            upload_status(),
            tabs,
        ])
    )
    return (tabs,)


@app.cell
def helpers(Image, np, os, sitk, tempfile):
    def save_to_tmp(file_obj):
        temp_dir = tempfile.mkdtemp(prefix="marimo_uploads_")
        safe_filename = os.path.basename(file_obj.name)
        file_path = os.path.join(temp_dir, safe_filename)
        with open(file_path, "wb") as f:
            f.write(file_obj.contents)
        return file_path

    def array_to_nifti_bytes(arr: np.ndarray) -> bytes:
        sitk_img = sitk.GetImageFromArray(arr.astype(np.uint8))
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "habitats_mask.nii.gz")
            sitk.WriteImage(sitk_img, out_path)
            with open(out_path, "rb") as f:
                return f.read()

    def extract_slice(arr, axis, idx):
        if arr.ndim == 2:
            return arr
        if axis == "Axial (Z)":
            return arr[idx, :, :]
        if axis == "Coronal (Y)":
            return np.flipud(arr[:, idx, :])
        return np.flipud(arr[:, :, idx])

    def stack_habitats(
        image_array, habitats, axis="Axial (Z)", slice_idx=None, vmin=None, vmax=None
    ):
        if image_array.ndim >= 3:
            axis_dim = {"Axial (Z)": 0, "Coronal (Y)": 1, "Sagittal (X)": 2}[axis]
            idx = (
                slice_idx
                if slice_idx is not None
                else image_array.shape[axis_dim] // 2
            )
            slice_img = extract_slice(image_array, axis, idx)
        else:
            slice_img = image_array

        img_min = float(vmin) if vmin is not None else float(image_array.min())
        img_max = float(vmax) if vmax is not None else float(image_array.max())
        clipped = np.clip(slice_img, img_min, img_max)
        base_norm = (
            (clipped - img_min) / (img_max - img_min + 1e-8) * 255
        ).astype(np.uint8)
        base = Image.fromarray(base_norm).convert("RGBA")

        alpha = 140
        colors = [
            (239, 68, 68),
            (34, 197, 94),
            (59, 130, 246),
            (234, 179, 8),
            (168, 85, 247),
            (6, 182, 212),
            (249, 115, 22),
            (236, 72, 153),
        ]

        for i, overlay in enumerate(habitats):
            color = colors[i % len(colors)]
            if overlay.ndim >= 3:
                axis_dim = {"Axial (Z)": 0, "Coronal (Y)": 1, "Sagittal (X)": 2}[axis]
                idx = (
                    slice_idx
                    if slice_idx is not None
                    else overlay.shape[axis_dim] // 2
                )
                slice_overlay = extract_slice(overlay, axis, idx)
            else:
                slice_overlay = overlay

            layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
            solid_color = Image.new("RGBA", base.size, color + (alpha,))
            mask_img = Image.fromarray((slice_overlay * 255).astype(np.uint8)).convert(
                "L"
            )
            layer.paste(solid_color, (0, 0), mask=mask_img)
            base = Image.alpha_composite(base, layer)

        return np.array(base.convert("RGB"))

    return array_to_nifti_bytes, extract_slice, save_to_tmp, stack_habitats


@app.cell
def tab_state(mo):
    get_active_tab, set_active_tab = mo.state("1. Data & Loading")
    return get_active_tab, set_active_tab

@app.cell
def stage_1_preprocessing_exec(
    ImageLoader,
    ImageProcessor,
    clip_max,
    clip_min,
    clip_mode,
    default_value,
    dim_reduction_method,
    discretize_bins,
    enable_clip,
    enable_clip_to_mask,
    enable_mw,
    enable_resampling,
    image_upload,
    mask_upload,
    mo,
    mw_bins,
    mw_channels,
    mw_features,
    mw_window_size,
    norm_max,
    norm_min,
    np,
    pca_mode,
    pca_n_components,
    pca_variance,
    random_state,
    round_intensities,
    run_prep_button,
    save_to_tmp,
    scaling_method,
    selected_sequences,
    spacing_x,
    spacing_y,
    spacing_z,
    standardize_after_mw,
    use_custom_default_val,
    use_random_state,
):
    clustering_input_image = None
    explained_variance = None
    loaded_images = []
    mask_array = None
    pca_applied = False
    selected_image_names = []
    stage_1_status = None

    if not image_upload.value or not mask_upload.value:
        stage_1_status = mo.md("*Upload image(s) and ROI mask in **Tab 1** to begin.*")
    elif not selected_sequences.value:
        stage_1_status = mo.callout(
            mo.md("Select at least one sequence in **Tab 1**."), kind="warn"
        )
    elif not run_prep_button.value:
        stage_1_status = mo.md(
            "*Configure preprocessing in **Tab 2** and click **1. Run Loading, Preprocessing & PCA**.*"
        )
    else:
        with mo.status.spinner(title="Stage 1: Loading -> Preprocessing -> PCA..."):
            loader = ImageLoader()
            mask_path = save_to_tmp(mask_upload.value[0])

            raw_mask = loader.load_image(mask_path)
            if enable_resampling.value:
                if raw_mask.ndim == 2:
                    target_spacing = (float(spacing_x.value), float(spacing_y.value))
                else:
                    target_spacing = (
                        float(spacing_x.value),
                        float(spacing_y.value),
                        float(spacing_z.value),
                    )
                mask_array = loader.load_image(
                    mask_path, target_spacing=target_spacing, is_mask=True
                )
            else:
                target_spacing = None
                mask_array = raw_mask

            mask_array = (mask_array > 0).astype(np.uint8)

            img_default_val = (
                float(default_value.value) if use_custom_default_val.value else None
            )

            active_set = set(selected_sequences.value)
            for file_info in image_upload.value:
                if file_info.name not in active_set:
                    continue
                img_path = save_to_tmp(file_info)
                arr = loader.load_image(
                    img_path,
                    target_spacing=target_spacing,
                    is_mask=False,
                    default_value=img_default_val,
                    round_intensities=round_intensities.value,
                )
                loaded_images.append(arr)
                selected_image_names.append(file_info.name)

            if len(loaded_images) > 1:
                stacked_image = np.stack(loaded_images, axis=-1)
            else:
                stacked_image = loaded_images[0]

            processor = ImageProcessor()
            processed_image = stacked_image.copy()

            if enable_clip.value:
                processed_image = processor.clip(
                    processed_image,
                    mask_array,
                    clip_range=(float(clip_min.value), float(clip_max.value)),
                    mode=clip_mode.value,
                )

            if scaling_method.value == "Standardize (Z-score)":
                processed_image = processor.standardize(processed_image, mask_array)
            elif scaling_method.value == "Normalize (Min-Max)":
                processed_image = processor.normalize(
                    processed_image,
                    mask_array,
                    feature_range=(float(norm_min.value), float(norm_max.value)),
                )
            elif scaling_method.value == "Discretize (Bins)":
                processed_image = processor.discretize(
                    processed_image, mask_array, bins=int(discretize_bins.value)
                )

            if enable_mw.value and mw_features.value:
                mw_idx = [
                    i
                    for i, name in enumerate(selected_image_names)
                    if name in mw_channels.value
                ]
                if mw_idx:
                    processed_image = processor.moving_window(
                        processed_image,
                        mask_array,
                        features=list(mw_features.value),
                        window_size=int(mw_window_size.value),
                        bins=int(mw_bins.value),
                        index=mw_idx if len(selected_image_names) > 1 else None,
                    )

            if standardize_after_mw.value:
                processed_image = processor.standardize(processed_image, mask_array)

            if enable_clip_to_mask.value:
                processed_image = processor.clip_to_mask(processed_image, mask_array)

            clustering_input_image = processed_image
            if dim_reduction_method.value == "PCA":
                _rs_arg = int(random_state.value) if use_random_state.value else None
                n_comp = (
                    int(pca_n_components.value)
                    if pca_mode.value == "Fixed components"
                    else float(pca_variance.value)
                )
                clustering_input_image = processor.reduce_dimensions(
                    processed_image,
                    mask_array,
                    n_components=n_comp,
                    random_state=_rs_arg,
                )
                explained_variance = processor.explained_variance_ratio
                pca_applied = True

        if pca_applied:
            stage_1_status = mo.callout(
                mo.md("*Preprocessing & PCA completed.*"), kind="success"
            )
        else:
            stage_1_status = mo.callout(
                mo.md(
                    "*Preprocessing completed (no PCA applied). "
                    "Proceed to **Tab 3 (Clustering)**.*"
                ),
                kind="success",
            )

    return (
        clustering_input_image,
        explained_variance,
        loaded_images,
        mask_array,
        pca_applied,
        selected_image_names,
        stage_1_status,
    )


@app.cell
def pca_preview_controls(clustering_input_image, mo, pca_applied):
    pc_x = None
    pc_y = None
    pc_slice_comp = None

    if pca_applied and clustering_input_image is not None:
        n_pcs = clustering_input_image.shape[-1]
        pc_options = {f"PC{i + 1}": i for i in range(n_pcs)}
        pc_x = mo.ui.dropdown(options=pc_options, value="PC1", label="Scatter X:")
        pc_y = mo.ui.dropdown(
            options=pc_options,
            value="PC2" if n_pcs > 1 else "PC1",
            label="Scatter Y:",
        )
        pc_slice_comp = mo.ui.dropdown(
            options=pc_options, value="PC1", label="Slice component:"
        )

    return pc_slice_comp, pc_x, pc_y


@app.cell
def show_pca_scatter(
    clustering_input_image,
    explained_variance,
    mask_array,
    mo,
    np,
    pc_x,
    pc_y,
    pca_applied,
    plt,
):
    pca_scatter_view = None
    if (
        pca_applied
        and clustering_input_image is not None
        and explained_variance is not None
    ):
        _total_var = float(np.sum(explained_variance)) * 100.0
        _var_str = ", ".join(
            [f"**PC{i + 1}:** {v * 100:.1f}%" for i, v in enumerate(explained_variance)]
        )

        _roi_vals = clustering_input_image[mask_array == 1]
        _rng = np.random.default_rng(42)
        _sample_n = min(len(_roi_vals), 4000)
        _idx = _rng.choice(len(_roi_vals), size=_sample_n, replace=False)
        _sub = _roi_vals[_idx]

        _fig, _ax = plt.subplots(figsize=(6, 4))
        _ix = pc_x.value
        _iy = pc_y.value
        _ax.scatter(_sub[:, _ix], _sub[:, _iy], s=4, alpha=0.4)
        _ax.set_xlabel(f"PC{_ix + 1}")
        _ax.set_ylabel(f"PC{_iy + 1}")
        _ax.set_title(f"PCA Space (subsample n={_sample_n})")
        _ax.grid(True, alpha=0.3)
        _fig.tight_layout()

        pca_scatter_view = mo.vstack([
            mo.md("## Stage 1 Preview: PCA Feature Space"),
            mo.callout(
                mo.md(
                    f"**Total explained variance ({len(explained_variance)} PCs):** {_total_var:.1f}%  \n{_var_str}"
                ),
                kind="info",
            ),
            mo.hstack([pc_x, pc_y], justify="start"),
            _fig,
        ])
    return(pca_scatter_view, )


@app.cell
def show_pca_slice(
    Image,
    base64,
    clustering_input_image,
    io,
    mask_array,
    mo,
    np,
    pc_slice_comp,
    pca_applied,
    plt,
):
    pca_slice_view = None
    if pca_applied and clustering_input_image is not None and pc_slice_comp is not None:
        _ic = pc_slice_comp.value
        _roi_comp = clustering_input_image[mask_array == 1, _ic]
        _vmin = float(_roi_comp.min())
        _vmax = float(_roi_comp.max())
        if _vmax <= _vmin:
            _vmax = _vmin + 1e-6
        _vmid = 0.5 * (_vmin + _vmax)

        _cmap = plt.get_cmap("viridis")
        _frames_b64 = []
        _z_indices = []

        if mask_array.ndim >= 3:
            _valid_z = np.where(np.any(mask_array == 1, axis=(1, 2)))[0]
            for _z in _valid_z:
                _sl = clustering_input_image[_z, :, :, _ic]
                _m = mask_array[_z, :, :] == 1
                _norm = np.clip((_sl - _vmin) / (_vmax - _vmin), 0.0, 1.0)
                _rgb = (_cmap(_norm)[..., :3] * 255).astype(np.uint8)
                _rgb[~_m] = (17, 17, 17)
                _buf = io.BytesIO()
                Image.fromarray(_rgb).save(_buf, format="PNG")
                _frames_b64.append(
                    "data:image/png;base64,"
                    + base64.b64encode(_buf.getvalue()).decode("ascii")
                )
                _z_indices.append(int(_z))
        else:
            _sl = clustering_input_image[:, :, _ic]
            _m = mask_array == 1
            _norm = np.clip((_sl - _vmin) / (_vmax - _vmin), 0.0, 1.0)
            _rgb = (_cmap(_norm)[..., :3] * 255).astype(np.uint8)
            _rgb[~_m] = (17, 17, 17)
            _buf = io.BytesIO()
            Image.fromarray(_rgb).save(_buf, format="PNG")
            _frames_b64.append(
                "data:image/png;base64,"
                + base64.b64encode(_buf.getvalue()).decode("ascii")
            )
            _z_indices.append(0)

        _start_pos = len(_frames_b64) // 2
        _max_pos = len(_frames_b64) - 1
        _frames_js = "[" + ",".join(f'"{u}"' for u in _frames_b64) + "]"
        _z_js = "[" + ",".join(str(z) for z in _z_indices) + "]"

        _pca_viewer_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
        <style>
          body {{
            margin: 0;
            padding: 8px 4px;
            font-family: system-ui, -apple-system, sans-serif;
            color: #222;
            background: transparent;
          }}
          .controls {{
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 10px;
            flex-wrap: wrap;
          }}
          button {{
            padding: 5px 10px;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            background: #f8fafc;
            cursor: pointer;
            font-weight: 600;
          }}
          button:hover {{ background: #e2e8f0; }}
          button:disabled {{ opacity: 0.4; cursor: not-allowed; }}
          input[type="range"] {{
            flex: 1;
            min-width: 180px;
            max-width: 380px;
            cursor: pointer;
          }}
          .viewer-row {{
            display: flex;
            align-items: stretch;
            gap: 14px;
            height: 380px;
          }}
          .stage {{
            flex: 1;
            background: #111;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
          }}
          #pcaImg {{
            height: 100%;
            width: auto;
            max-width: 100%;
            object-fit: contain;
            display: block;
            user-select: none;
          }}
          .colorbar-wrap {{
            display: flex;
            align-items: stretch;
            gap: 6px;
            padding: 4px 0;
            width: 76px;
            flex-shrink: 0;
          }}
          .colorbar {{
            width: 16px;
            border-radius: 4px;
            background: linear-gradient(
              to top,
              #440154 0%,
              #3b528b 25%,
              #21918c 50%,
              #5ec962 75%,
              #fde725 100%
            );
          }}
          .cb-labels {{
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            font-size: 12px;
            color: #475569;
            font-variant-numeric: tabular-nums;
          }}
        </style>
        </head>
        <body>
          <div class="controls" style="display: {'flex' if _max_pos > 0 else 'none'};">
            <button id="prevBtn">◀ -1</button>
            <input id="slider" type="range" min="0" max="{_max_pos}" value="{_start_pos}" step="1" />
            <span id="zLabel" style="font-size: 13px; color: #334155; font-weight: 600;"></span>
            <button id="nextBtn">+1 ▶</button>
          </div>
          <div class="viewer-row">
            <div class="stage" id="stage">
              <img id="pcaImg" src="{_frames_b64[_start_pos]}" alt="PCA slice" />
            </div>
            <div class="colorbar-wrap">
              <div class="colorbar"></div>
              <div class="cb-labels">
                <span>{_vmax:.2f}</span>
                <span>{_vmid:.2f}</span>
                <span>{_vmin:.2f}</span>
              </div>
            </div>
          </div>
          <script>
            const frames = {_frames_js};
            const zIndices = {_z_js};
            const preloaded = frames.map(src => {{
              const im = new Image();
              im.src = src;
              return im;
            }});

            const img = document.getElementById("pcaImg");
            const slider = document.getElementById("slider");
            const zLabel = document.getElementById("zLabel");
            const prevBtn = document.getElementById("prevBtn");
            const nextBtn = document.getElementById("nextBtn");
            const stage = document.getElementById("stage");

            let pos = {_start_pos};
            const maxPos = {_max_pos};

            function setPos(idx) {{
              pos = Math.max(0, Math.min(maxPos, parseInt(idx, 10) || 0));
              img.src = preloaded[pos].src;
              slider.value = pos;
              zLabel.textContent = `Z = ${{zIndices[pos]}} (${{pos + 1}} / ${{maxPos + 1}} ROI slices)`;
              prevBtn.disabled = pos <= 0;
              nextBtn.disabled = pos >= maxPos;
            }}

            slider.addEventListener("input", (e) => setPos(e.target.value));
            prevBtn.addEventListener("click", () => setPos(pos - 1));
            nextBtn.addEventListener("click", () => setPos(pos + 1));

            stage.addEventListener("wheel", (e) => {{
              if (maxPos === 0) return;
              e.preventDefault();
              setPos(pos + (e.deltaY > 0 ? 1 : -1));
            }}, {{ passive: false }});

            setPos(pos);
          </script>
        </body>
        </html>
        """

        pca_slice_view = mo.vstack([
            mo.md(f"### PC{_ic + 1} Spatial Map (ROI slices only)"),
            pc_slice_comp,
            mo.iframe(_pca_viewer_html, height="450px", width="100%"),
        ])
    return(pca_slice_view, )


@app.cell
def stage_2_clustering_exec(
    GaussianMixture,
    HabitatsExtractor,
    algorithm,
    calinski_harabasz_score,
    clustering_input_image,
    criterion,
    davies_bouldin_score,
    gmm_covariance,
    habitats_number,
    habitats_range,
    mask_array,
    max_iter,
    mo,
    n_init,
    np,
    random_state,
    run_cluster_button,
    selection_mode,
    silhouette_score,
    use_random_state,
):
    clustering_metrics = None
    combined_mask = None
    habitats_list = None
    scores_df = None
    stage_2_status = None

    if clustering_input_image is None:
        stage_2_status = mo.md("*Complete **Stage 1** first.*")
    elif not run_cluster_button.value:
        stage_2_status = mo.callout(
            mo.md(
                "*Stage 1 data updated. Previous clustering results were cleared — "
                "configure clustering in **Tab 3** and click **2. Run Habitat Clustering**.*"
            ),
            kind="warn",
        )
    else:
        with mo.status.spinner(title="Stage 2: Running habitat clustering & metrics..."):
            hab_extractor = HabitatsExtractor()
            _rs_arg = int(random_state.value) if use_random_state.value else None

            if selection_mode.value == "Fixed":
                n_habitats_arg = int(habitats_number.value)
                criterion_arg = None
                model_kwargs = {
                    "max_iter": int(max_iter.value),
                    "n_init": int(n_init.value),
                }
                if algorithm.value == "gmm":
                    model_kwargs["covariance_type"] = gmm_covariance.value
            else:
                n_habitats_arg = tuple(int(x) for x in habitats_range.value)
                criterion_arg = list(criterion.value)
                model_kwargs = {}

            extractor_result = hab_extractor.execute(
                image=clustering_input_image,
                mask=mask_array,
                n_habitats=n_habitats_arg,
                algorithm=algorithm.value,
                criterion=criterion_arg,
                random_state=_rs_arg,
                **model_kwargs,
            )

            scores_df = getattr(hab_extractor, "scores", None)

            combined_mask = extractor_result.astype(np.uint8)
            habitats_list = [
                (combined_mask == i).astype(np.uint8)
                for i in np.unique(combined_mask)
                if i > 0
            ]

            X_roi = hab_extractor._extract_image_features(
                clustering_input_image, mask_array
            )
            roi_labels = combined_mask[mask_array == 1] - 1
            n_found = len(habitats_list)
            clustering_metrics = {"Habitats (k)": n_found}

            if len(np.unique(roi_labels)) >= 2:
                clustering_metrics["Silhouette Score"] = float(
                    silhouette_score(
                        X_roi,
                        roi_labels,
                        sample_size=min(len(X_roi), 5000),
                        random_state=_rs_arg,
                    )
                )
                clustering_metrics["Calinski-Harabasz"] = float(
                    calinski_harabasz_score(X_roi, roi_labels)
                )
                clustering_metrics["Davies-Bouldin"] = float(
                    davies_bouldin_score(X_roi, roi_labels)
                )
                if algorithm.value == "gmm":
                    gmm_eval = GaussianMixture(
                        n_components=n_found, random_state=_rs_arg, **model_kwargs
                    )
                    gmm_eval.fit(X_roi)
                    clustering_metrics["AIC"] = float(gmm_eval.aic(X_roi))
                    clustering_metrics["BIC"] = float(gmm_eval.bic(X_roi))

        stage_2_status = mo.callout(mo.md("*Clustering completed.*"), kind="success")

    return clustering_metrics, combined_mask, habitats_list, scores_df, stage_2_status

@app.cell
def vis_controls(loaded_images, mo, selected_image_names):
    axis_selector = None
    channel_selector = None
    sera_channel_selector = None
    show_mask_overlay = mo.ui.checkbox(value=True, label="Show habitat mask")

    if loaded_images:
        if len(loaded_images) > 1:
            channel_selector = mo.ui.dropdown(
                options={name: idx for idx, name in enumerate(selected_image_names)},
                value=selected_image_names[0],
                label="Background image:",
            )
        sera_channel_selector = mo.ui.dropdown(
            options={name: idx for idx, name in enumerate(selected_image_names)},
            value=selected_image_names[0],
            label="Sequence for PySERA feature extraction:",
        )
        if loaded_images[0].ndim >= 3:
            axis_selector = mo.ui.radio(
                options=["Axial (Z)", "Coronal (Y)", "Sagittal (X)"],
                value="Axial (Z)",
                inline=True,
                label="Slice plane:",
            )
    return axis_selector, channel_selector, sera_channel_selector, show_mask_overlay


@app.cell
def show_results_viewer(
    Image,
    array_to_nifti_bytes,
    axis_selector,
    base64,
    channel_selector,
    combined_mask,
    habitats_list,
    io,
    loaded_images,
    mo,
    show_mask_overlay,
    stack_habitats,
):
    cluster_viewer_view = None
    if loaded_images and habitats_list is not None:
        _ch_idx = channel_selector.value if channel_selector is not None else 0
        _base_img = loaded_images[_ch_idx]
        _axis = axis_selector.value if axis_selector is not None else "Axial (Z)"
        _vmin, _vmax = float(_base_img.min()), float(_base_img.max())

        _active_habitats = habitats_list if show_mask_overlay.value else []
        _frames_b64 = []
        if _base_img.ndim >= 3:
            _axis_dim = {"Axial (Z)": 0, "Coronal (Y)": 1, "Sagittal (X)": 2}[_axis]
            _n_slices = _base_img.shape[_axis_dim]
            for _idx in range(_n_slices):
                _arr = stack_habitats(
                    _base_img,
                    _active_habitats,
                    axis=_axis,
                    slice_idx=_idx,
                    vmin=_vmin,
                    vmax=_vmax,
                )
                _buf = io.BytesIO()
                Image.fromarray(_arr).save(_buf, format="PNG")
                _frames_b64.append(
                    "data:image/png;base64,"
                    + base64.b64encode(_buf.getvalue()).decode("ascii")
                )
        else:
            _arr = stack_habitats(_base_img, _active_habitats, vmin=_vmin, vmax=_vmax)
            _buf = io.BytesIO()
            Image.fromarray(_arr).save(_buf, format="PNG")
            _frames_b64.append(
                "data:image/png;base64,"
                + base64.b64encode(_buf.getvalue()).decode("ascii")
            )

        _start_idx = len(_frames_b64) // 2
        _max_idx = len(_frames_b64) - 1
        _frames_js = "[" + ",".join(f'"{u}"' for u in _frames_b64) + "]"

        _viewer_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
        <style>
          body {{
            margin: 0;
            padding: 8px 4px;
            font-family: system-ui, -apple-system, sans-serif;
            color: #222;
            background: transparent;
          }}
          .controls {{
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 12px;
            flex-wrap: wrap;
          }}
          button {{
            padding: 6px 12px;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            background: #f8fafc;
            cursor: pointer;
            font-weight: 600;
          }}
          button:hover {{ background: #e2e8f0; }}
          button:disabled {{ opacity: 0.4; cursor: not-allowed; }}
          input[type="range"] {{
            flex: 1;
            min-width: 180px;
            max-width: 420px;
            cursor: pointer;
          }}
          input[type="number"] {{
            width: 68px;
            padding: 5px 6px;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            text-align: center;
          }}
          .stage {{
            width: 100%;
            height: 460px;
            background: #111;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
          }}
          #sliceImg {{
            height: 100%;
            width: auto;
            max-width: 100%;
            object-fit: contain;
            display: block;
            user-select: none;
          }}
        </style>
        </head>
        <body>
          <div class="controls" style="display: {'flex' if _max_idx > 0 else 'none'};">
            <button id="prevBtn">◀ -1</button>
            <input id="slider" type="range" min="0" max="{_max_idx}" value="{_start_idx}" step="1" />
            <input id="numInput" type="number" min="0" max="{_max_idx}" value="{_start_idx}" />
            <span style="font-size: 13px; color: #64748b;">/ {_max_idx}</span>
            <button id="nextBtn">+1 ▶</button>
          </div>
          <div class="stage" id="stage">
            <img id="sliceImg" src="{_frames_b64[_start_idx]}" alt="Habitat slice" />
          </div>
          <script>
            const frames = {_frames_js};
            const preloaded = frames.map(src => {{
              const im = new Image();
              im.src = src;
              return im;
            }});

            const img = document.getElementById("sliceImg");
            const slider = document.getElementById("slider");
            const numInput = document.getElementById("numInput");
            const prevBtn = document.getElementById("prevBtn");
            const nextBtn = document.getElementById("nextBtn");
            const stage = document.getElementById("stage");

            let current = {_start_idx};
            const maxIdx = {_max_idx};

            function setSlice(idx) {{
              current = Math.max(0, Math.min(maxIdx, parseInt(idx, 10) || 0));
              img.src = preloaded[current].src;
              slider.value = current;
              numInput.value = current;
              prevBtn.disabled = current <= 0;
              nextBtn.disabled = current >= maxIdx;
            }}

            slider.addEventListener("input", (e) => setSlice(e.target.value));
            numInput.addEventListener("change", (e) => setSlice(e.target.value));
            prevBtn.addEventListener("click", () => setSlice(current - 1));
            nextBtn.addEventListener("click", () => setSlice(current + 1));

            stage.addEventListener("wheel", (e) => {{
              if (maxIdx === 0) return;
              e.preventDefault();
              setSlice(current + (e.deltaY > 0 ? 1 : -1));
            }}, {{ passive: false }});

            setSlice(current);
          </script>
        </body>
        </html>
        """

        _mask_dl = mo.download(
            data=array_to_nifti_bytes(combined_mask),
            filename="habitats_mask.nii.gz",
            label="Download Habitats Mask (.nii.gz)",
        )
        _top_controls = [
            c
            for c in [channel_selector, axis_selector, show_mask_overlay, _mask_dl]
            if c is not None
        ]
        cluster_viewer_view = mo.vstack([
            mo.md("## Stage 2 Results: Clusterization"),
            mo.hstack(_top_controls, justify="start"),
            mo.iframe(_viewer_html, height="540px", width="100%"),
        ])
    return(cluster_viewer_view, )


@app.cell
def show_clustering_metrics(clustering_metrics, mo, scores_df):
    cluster_metrics_view = None
    if clustering_metrics:
        _cards = [
            mo.stat(
                label="Habitats (k)",
                value=str(clustering_metrics["Habitats (k)"]),
                bordered=True,
            )
        ]
        if "Silhouette Score" in clustering_metrics:
            _cards.append(
                mo.stat(
                    label="Silhouette Score",
                    value=f"{clustering_metrics['Silhouette Score']:.4f}",
                    caption="Higher is better [-1, 1]",
                    bordered=True,
                )
            )
        if "Calinski-Harabasz" in clustering_metrics:
            _cards.append(
                mo.stat(
                    label="Calinski-Harabasz",
                    value=f"{clustering_metrics['Calinski-Harabasz']:.2f}",
                    caption="Higher is better",
                    bordered=True,
                )
            )
        if "Davies-Bouldin" in clustering_metrics:
            _cards.append(
                mo.stat(
                    label="Davies-Bouldin",
                    value=f"{clustering_metrics['Davies-Bouldin']:.4f}",
                    caption="Lower is better",
                    bordered=True,
                )
            )
        if "AIC" in clustering_metrics:
            _cards.append(
                mo.stat(
                    label="AIC (GMM)",
                    value=f"{clustering_metrics['AIC']:.2f}",
                    caption="Lower is better",
                    bordered=True,
                )
            )
        if "BIC" in clustering_metrics:
            _cards.append(
                mo.stat(
                    label="BIC (GMM)",
                    value=f"{clustering_metrics['BIC']:.2f}",
                    caption="Lower is better",
                    bordered=True,
                )
            )

        _parts = [
            mo.md("### Clustering Evaluation Metrics"),
            mo.hstack(_cards, widths="equal"),
        ]
        if scores_df is not None:
            _parts.extend([
                mo.md("### Auto-Range Selection Scores (Median k chosen)"),
                mo.ui.table(scores_df, selection=None),
            ])
        cluster_metrics_view = mo.vstack(_parts)
    return(cluster_metrics_view, )


@app.cell
def stage_3_features_exec(
    FEATURE_GROUPS,
    FeaturesExtractor,
    combined_mask,
    feature_categories,
    loaded_images,
    mo,
    np,
    run_features_button,
    sera_aggregation_lesion,
    sera_apply_preprocessing,
    sera_bin_size,
    sera_channel_selector,
    sera_dimensions,
    sera_dl_model,
    sera_enable_parallelism,
    sera_extraction_mode,
    sera_feature_value_mode,
    sera_min_roi_volume,
    sera_num_workers,
    sera_roi_num,
    sera_roi_selection_mode,
    sub_diag,
    sub_intensity,
    sub_morphology,
    sub_texture,
):
    features_df = None
    stage_3_status = None

    if combined_mask is None:
        stage_3_status = mo.md(
            "*Complete **Stage 2 (Clustering)** before extracting radiomic features.*"
        )
    elif not run_features_button.value:
        stage_3_status = mo.vstack([
            sera_channel_selector
            if sera_channel_selector is not None
            else mo.md(""),
            mo.callout(
                mo.md(
                    "*Configure PySERA in **Tab 4** and click "
                    "**3. Extract Radiomic Features (PySERA)** to compute features for the current habitats.*"
                ),
                kind="info",
            ),
        ])
    else:
        with mo.status.spinner(
            title="Stage 3: Extracting radiomic features via PySERA..."
        ):
            _ch_idx = (
                sera_channel_selector.value
                if sera_channel_selector is not None
                else 0
            )
            _target_img = loaded_images[_ch_idx]

            img_for_sera = (
                np.expand_dims(_target_img, axis=0)
                if _target_img.ndim == 2
                else _target_img
            )
            mask_for_sera = (
                np.expand_dims(combined_mask, axis=0)
                if combined_mask.ndim == 2
                else combined_mask
            )

            prefix_map = {}
            for _group_dict in FEATURE_GROUPS.values():
                for _key, (_label, _sera_code) in _group_dict.items():
                    prefix_map[_key] = _sera_code

            _cat_widget_map = {
                "Intensity & Statistics": sub_intensity,
                "Morphology & Shape": sub_morphology,
                "Texture Matrices": sub_texture,
                "Diagnostics": sub_diag,
            }

            selected_keys = []
            for _cat in feature_categories.value:
                selected_keys.extend(_cat_widget_map[_cat].value)

            if selected_keys:
                selected_cats = [
                    prefix_map[k] for k in selected_keys if k in prefix_map
                ]
            else:
                selected_cats = list(prefix_map.values())

            dims_str = (
                ", ".join(sera_dimensions.value)
                if sera_dimensions.value
                else "1st, 2D, 2_5D, 3D"
            )
            workers_val = sera_num_workers.value.strip() or "auto"

            params = {
                "extraction_mode": sera_extraction_mode.value,
                "min_roi_volume": int(sera_min_roi_volume.value),
                "feature_value_mode": sera_feature_value_mode.value,
                "roi_selection_mode": sera_roi_selection_mode.value,
                "roi_num": int(sera_roi_num.value),
                "apply_preprocessing": bool(sera_apply_preprocessing.value),
                "aggregation_lesion": bool(sera_aggregation_lesion.value),
                "enable_parallelism": bool(sera_enable_parallelism.value),
                "num_workers": workers_val,
            }

            if sera_extraction_mode.value == "handcrafted_feature":
                params["categories"] = ", ".join(selected_cats)
                params["dimensions"] = dims_str
                params["bin_size"] = int(sera_bin_size.value)
            else:
                params["deep_learning_model"] = sera_dl_model.value

            feat_extractor = FeaturesExtractor(params=params)
            features_df = feat_extractor.execute(img_for_sera, mask_for_sera)

        stage_3_status = mo.callout(
            mo.md("*Feature extraction completed.*"), kind="success"
        )

    return features_df, stage_3_status


@app.cell
def show_features(features_df, mo, sera_channel_selector):
    features_view = None
    if features_df is not None:
        _csv_bytes = features_df.to_csv(index=False).encode("utf-8")
        _download_btn = mo.download(
            data=_csv_bytes,
            filename="habitats_features.csv",
            label="Download CSV",
        )
        features_view = mo.vstack([
            mo.md("## Stage 3 Results: Radiomic Features"),
            mo.hstack(
                [sera_channel_selector, _download_btn]
                if sera_channel_selector is not None
                else [_download_btn],
                justify="start",
            ),
            mo.ui.table(features_df, selection=None),
        ])
    return(features_view, )


if __name__ == "__main__":
    app.run()