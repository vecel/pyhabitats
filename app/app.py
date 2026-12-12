import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def imports():
    import os
    import tempfile
    import marimo as mo
    import numpy as np
    import pandas as pd
    import io
    import base64
    from PIL import Image
    from sklearn.metrics import calinski_harabasz_score, silhouette_score
    from sklearn.mixture import GaussianMixture

    from pyhabitats.image_loader import ImageLoader
    from pyhabitats.preprocessing import ImageProcessor
    from pyhabitats.habitats_extractor import HabitatsExtractor
    from pyhabitats.features_extractor import FeaturesExtractor

    return (
        FeaturesExtractor,
        GaussianMixture,
        HabitatsExtractor,
        Image,
        ImageLoader,
        ImageProcessor,
        calinski_harabasz_score,
        mo,
        np,
        os,
        pd,
        silhouette_score,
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

    enable_resampling = mo.ui.switch(value=False, label="Enable resampling (target spacing)")
    spacing_x = mo.ui.number(value=1.0, start=0.01, stop=50.0, step=0.1, label="Spacing X (mm)")
    spacing_y = mo.ui.number(value=1.0, start=0.01, stop=50.0, step=0.1, label="Spacing Y (mm)")
    spacing_z = mo.ui.number(value=1.0, start=0.01, stop=50.0, step=0.1, label="Spacing Z (mm, ignored for 2D)")
    round_intensities = mo.ui.checkbox(value=False, label="Round intensities (recommended for CT)")
    use_custom_default_val = mo.ui.checkbox(value=False, label="Custom padding value (default: image min)")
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
def ui_stage_2_preprocessing(ImageProcessor, mo):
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
        options=["None", "Standardize (Z-score)", "Normalize (Min-Max)", "Discretize (Bins)"],
        value="None",
        label="Scaling / Discretization:",
    )
    norm_min = mo.ui.number(value=0.0, step=0.1, label="Normalize min")
    norm_max = mo.ui.number(value=1.0, step=0.1, label="Normalize max")
    discretize_bins = mo.ui.number(value=32, start=2, stop=256, step=1, label="Discretization bins")

    enable_mw = mo.ui.switch(
        value=False,
        label="Enable Moving Window feature maps (replaces raw intensities for clustering)",
    )
    mw_window_size = mo.ui.number(value=3, start=3, stop=15, step=2, label="Window size (odd integer)")
    mw_bins = mo.ui.number(value=32, start=2, stop=256, step=1, label="Bins (for entropy/uniformity/NGTDM)")
    mw_firstorder = mo.ui.multiselect(
        options=sorted(ImageProcessor.FIRSTORDER_FEATURES),
        value=["firstorder_mean", "firstorder_entropy"],
        label="First-order window features:",
    )
    mw_ngtdm = mo.ui.multiselect(
        options=sorted(ImageProcessor.NGTDM_FEATURES),
        value=[],
        label="NGTDM window features:",
    )

    enable_clip_to_mask = mo.ui.checkbox(
        value=False, label="Zero out voxels outside ROI (clip_to_mask)"
    )

    return (
        clip_max,
        clip_min,
        clip_mode,
        discretize_bins,
        enable_clip,
        enable_clip_to_mask,
        enable_mw,
        mw_bins,
        mw_firstorder,
        mw_ngtdm,
        mw_window_size,
        norm_max,
        norm_min,
        scaling_method,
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

    use_random_state = mo.ui.checkbox(value=True, label="Fix random seed (reproducibility)")
    random_state = mo.ui.number(value=42, start=0, stop=99999, step=1, label="Random state")

    max_iter = mo.ui.number(value=300, start=10, stop=2000, step=10, label="max_iter")
    n_init = mo.ui.number(value=10, start=1, stop=50, step=1, label="n_init")
    gmm_covariance = mo.ui.dropdown(
        options=["full", "tied", "diag", "spherical"],
        value="full",
        label="GMM covariance_type:",
    )

    return (
        algorithm,
        gmm_covariance,
        habitats_number,
        habitats_range,
        max_iter,
        n_init,
        random_state,
        selection_mode,
        use_random_state,
    )


@app.cell
def criterion_ui(algorithm, mo):
    if algorithm.value == "gmm":
        options = ["calinski-harabasz", "silhouette", "aic", "bic"]
    else:
        options = ["calinski-harabasz", "silhouette"]

    criterion = mo.ui.dropdown(
        options=options,
        value="silhouette",
        label="Scoring criterion:",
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

    start_button = mo.ui.run_button(label="Start analysis", kind="success")

    return (
        feature_categories,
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
        start_button,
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
    criterion,
    default_value,
    discretize_bins,
    enable_clip,
    enable_clip_to_mask,
    enable_mw,
    enable_resampling,
    feature_categories,
    gmm_covariance,
    habitats_number,
    habitats_range,
    image_upload,
    mask_upload,
    max_iter,
    mo,
    mw_bins,
    mw_firstorder,
    mw_ngtdm,
    mw_window_size,
    n_init,
    norm_max,
    norm_min,
    random_state,
    round_intensities,
    scaling_method,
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
    spacing_x,
    spacing_y,
    spacing_z,
    start_button,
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
            mo.hstack([mw_window_size, mw_bins], justify="start"),
            mo.hstack([mw_firstorder, mw_ngtdm], widths="equal"),
        ])
        if enable_mw.value
        else mo.md("")
    )

    tab_2 = mo.vstack([
        mo.md("### Image Preprocessing (`ImageProcessor`)"),
        mo.md("*Applied sequentially inside the ROI before habitat clustering.*"),
        enable_clip,
        _clip_ui,
        mo.md("---"),
        scaling_method,
        _scale_ui,
        mo.md("---"),
        enable_mw,
        _mw_ui,
        mo.md("---"),
        enable_clip_to_mask,
    ])

    if selection_mode.value == "Fixed":
        _hab_controls = mo.hstack([algorithm, habitats_number], justify="start")
    else:
        _hab_controls = mo.hstack([algorithm, habitats_range, criterion], justify="start")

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
        mo.hstack([use_random_state, random_state if use_random_state.value else mo.md("")], justify="start"),
        mo.accordion({
            "Advanced Model Parameters": mo.vstack([
                mo.hstack(_adv_model_controls, justify="start"),
                mo.md(_adv_note),
            ])
        }),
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
        mo.hstack([sera_feature_value_mode, sera_roi_selection_mode, sera_roi_num], justify="start"),
        mo.hstack([sera_apply_preprocessing, sera_aggregation_lesion], justify="start"),
        mo.hstack([sera_enable_parallelism, sera_num_workers], justify="start"),
    ])

    tab_4 = mo.vstack([
        mo.md("### Radiomic Feature Extraction (`PySERA`)"),
        sera_extraction_mode,
        _handcrafted_ui,
        mo.accordion({
            "PySERA Hyperparameters (process_batch)": _sera_hyperparams_ui
        }),
    ])

    tabs = mo.ui.tabs({
        "1. Data & Loading": tab_1,
        "2. Preprocessing": tab_2,
        "3. Clustering": tab_3,
        "4. Radiomic Features": tab_4,
    })

    mo.vstack([
        mo.md("# PyHabitats Analysis Workbench"),
        upload_status(),
        tabs,
        mo.md("---"),
        mo.hstack([start_button], justify="center"),
    ])


@app.cell
def helpers(Image, np, os, tempfile):
    def save_to_tmp(file_obj):
        temp_dir = tempfile.mkdtemp(prefix="marimo_uploads_")
        safe_filename = os.path.basename(file_obj.name)
        file_path = os.path.join(temp_dir, safe_filename)
        with open(file_path, "wb") as f:
            f.write(file_obj.contents)
        return file_path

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
            idx = slice_idx if slice_idx is not None else image_array.shape[axis_dim] // 2
            slice_img = extract_slice(image_array, axis, idx)
        else:
            slice_img = image_array

        img_min = float(vmin) if vmin is not None else float(image_array.min())
        img_max = float(vmax) if vmax is not None else float(image_array.max())
        clipped = np.clip(slice_img, img_min, img_max)
        base_norm = ((clipped - img_min) / (img_max - img_min + 1e-8) * 255).astype(np.uint8)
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
                idx = slice_idx if slice_idx is not None else overlay.shape[axis_dim] // 2
                slice_overlay = extract_slice(overlay, axis, idx)
            else:
                slice_overlay = overlay

            layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
            solid_color = Image.new("RGBA", base.size, color + (alpha,))
            mask_img = Image.fromarray((slice_overlay * 255).astype(np.uint8)).convert("L")
            layer.paste(solid_color, (0, 0), mask=mask_img)
            base = Image.alpha_composite(base, layer)

        return np.array(base.convert("RGB"))


@app.cell
def processing(
    FEATURE_GROUPS,
    FeaturesExtractor,
    GaussianMixture,
    HabitatsExtractor,
    ImageLoader,
    ImageProcessor,
    algorithm,
    calinski_harabasz_score,
    clip_max,
    clip_min,
    clip_mode,
    criterion,
    default_value,
    discretize_bins,
    enable_clip,
    enable_clip_to_mask,
    enable_mw,
    enable_resampling,
    feature_categories,
    gmm_covariance,
    habitats_number,
    habitats_range,
    image_upload,
    mask_upload,
    max_iter,
    mo,
    mw_bins,
    mw_firstorder,
    mw_ngtdm,
    mw_window_size,
    n_init,
    norm_max,
    norm_min,
    np,
    random_state,
    round_intensities,
    save_to_tmp,
    scaling_method,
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
    silhouette_score,
    spacing_x,
    spacing_y,
    spacing_z,
    start_button,
    sub_diag,
    sub_intensity,
    sub_morphology,
    sub_texture,
    use_custom_default_val,
    use_random_state,
):
    mo.stop(
        not image_upload.value or not mask_upload.value,
        mo.md("*Please upload both image(s) and mask in **Step 1** to proceed.*"),
    )

    mo.stop(
        not start_button.value,
        mo.md("*Configure parameters across the tabs and click **Start analysis** to begin.*"),
    )

    features_df = None
    habitats_list = None
    loaded_images = []
    image_names = []
    scores_df = None
    clustering_metrics = {}

    with mo.status.spinner(
        title="Running pipeline: Loading -> Preprocessing -> Clustering -> Metrics -> PySERA features..."
    ):
        loader = ImageLoader()
        mask_path = save_to_tmp(mask_upload.value[0])

        raw_mask = loader.load_image(mask_path)
        if enable_resampling.value:
            if raw_mask.ndim == 2:
                target_spacing = (float(spacing_x.value), float(spacing_y.value))
            else:
                target_spacing = (float(spacing_x.value), float(spacing_y.value), float(spacing_z.value))
            mask_array = loader.load_image(
                mask_path, target_spacing=target_spacing, is_mask=True
            )
        else:
            target_spacing = None
            mask_array = raw_mask

        img_default_val = float(default_value.value) if use_custom_default_val.value else None

        for file_info in image_upload.value:
            img_path = save_to_tmp(file_info)
            arr = loader.load_image(
                img_path,
                target_spacing=target_spacing,
                is_mask=False,
                default_value=img_default_val,
                round_intensities=round_intensities.value,
            )
            loaded_images.append(arr)
            image_names.append(file_info.name)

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

        if enable_mw.value:
            mw_feats = list(mw_firstorder.value) + list(mw_ngtdm.value)
            if mw_feats:
                processed_image = processor.moving_window(
                    processed_image,
                    mask_array,
                    features=mw_feats,
                    window_size=int(mw_window_size.value),
                    bins=int(mw_bins.value),
                )

        if enable_clip_to_mask.value:
            processed_image = processor.clip_to_mask(processed_image, mask_array)

        hab_extractor = HabitatsExtractor()
        rs_arg = int(random_state.value) if use_random_state.value else None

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
            criterion_arg = criterion.value
            model_kwargs = {}

        extractor_result = hab_extractor.execute(
            image=processed_image,
            mask=mask_array,
            n_habitats=n_habitats_arg,
            algorithm=algorithm.value,
            criterion=criterion_arg,
            random_state=rs_arg,
            **model_kwargs,
        )

        scores_df = getattr(hab_extractor, "scores", None)

        combined_mask = extractor_result.astype(np.uint8)
        habitats_list = [
            (combined_mask == i).astype(np.uint8)
            for i in np.unique(combined_mask)
            if i > 0
        ]

        X_roi = hab_extractor._extract_image_features(processed_image, mask_array)
        roi_labels = combined_mask[mask_array == 1] - 1
        n_found = len(habitats_list)
        clustering_metrics = {"Habitats (k)": n_found}

        if len(np.unique(roi_labels)) >= 2:
            clustering_metrics["Silhouette Score"] = float(
                silhouette_score(X_roi, roi_labels, random_state=rs_arg)
            )
            clustering_metrics["Calinski-Harabasz"] = float(
                calinski_harabasz_score(X_roi, roi_labels)
            )
            if algorithm.value == "gmm":
                gmm_eval = GaussianMixture(
                    n_components=n_found, random_state=rs_arg, **model_kwargs
                )
                gmm_eval.fit(X_roi)
                clustering_metrics["AIC"] = float(gmm_eval.aic(X_roi))
                clustering_metrics["BIC"] = float(gmm_eval.bic(X_roi))

        img_for_sera = (
            np.expand_dims(loaded_images[0], axis=0)
            if loaded_images[0].ndim == 2
            else loaded_images[0]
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
            selected_cats = [prefix_map[k] for k in selected_keys if k in prefix_map]
        else:
            selected_cats = list(prefix_map.values())

        dims_str = ", ".join(sera_dimensions.value) if sera_dimensions.value else "1st, 2D, 2_5D, 3D"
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

    return (
        clustering_metrics,
        features_df,
        habitats_list,
        image_names,
        loaded_images,
        scores_df,
    )

@app.cell
def show_results_viewer(
    axis_selector,
    base64,
    channel_selector,
    habitats_list,
    io,
    loaded_images,
    mo,
    stack_habitats,
    Image,
):
    _out = None
    if loaded_images and habitats_list is not None:
        _ch_idx = channel_selector.value if channel_selector is not None else 0
        _base_img = loaded_images[_ch_idx]
        _axis = axis_selector.value if axis_selector is not None else "Axial (Z)"
        _vmin, _vmax = float(_base_img.min()), float(_base_img.max())

        _frames_b64 = []
        if _base_img.ndim >= 3:
            _axis_dim = {"Axial (Z)": 0, "Coronal (Y)": 1, "Sagittal (X)": 2}[_axis]
            _n_slices = _base_img.shape[_axis_dim]
            for _idx in range(_n_slices):
                _arr = stack_habitats(
                    _base_img,
                    habitats_list,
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
            _arr = stack_habitats(_base_img, habitats_list, vmin=_vmin, vmax=_vmax)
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

        _top_controls = [c for c in [channel_selector, axis_selector] if c is not None]
        _out = mo.vstack([
            mo.md("## Clusterization Results"),
            mo.hstack(_top_controls, justify="start") if _top_controls else mo.md(""),
            mo.iframe(_viewer_html, height="540px", width="100%"),
        ])
    _out

@app.cell
def vis_controls(image_names, loaded_images, mo):
    axis_selector = None
    channel_selector = None

    if loaded_images:
        if len(loaded_images) > 1:
            channel_selector = mo.ui.dropdown(
                options={name: idx for idx, name in enumerate(image_names)},
                value=image_names[0],
                label="Background image:",
            )
        if loaded_images[0].ndim >= 3:
            axis_selector = mo.ui.radio(
                options=["Axial (Z)", "Coronal (Y)", "Sagittal (X)"],
                value="Axial (Z)",
                inline=True,
                label="Slice plane:",
            )
    return axis_selector, channel_selector



@app.cell
def show_clustering_metrics(clustering_metrics, mo, scores_df):
    _out = None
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
            mo.md("## Clustering Evaluation Metrics"),
            mo.hstack(_cards, widths="equal"),
        ]
        if scores_df is not None:
            _parts.extend([
                mo.md("### Auto-Range Selection Scores"),
                mo.ui.table(scores_df, selection=None),
            ])
        _out = mo.vstack(_parts)
    _out


@app.cell
def show_features(features_df, mo):
    _out = None
    if features_df is not None:
        _csv_bytes = features_df.to_csv(index=False).encode("utf-8")
        _download_btn = mo.download(
            data=_csv_bytes,
            filename="habitats_features.csv",
            label="Download CSV",
        )
        _out = mo.vstack([
            mo.md("## Radiomic Features"),
            _download_btn,
            mo.ui.table(features_df, selection=None),
        ])
    _out


if __name__ == "__main__":
    app.run()