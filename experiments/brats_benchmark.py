import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from tqdm import tqdm

from pyhabitats.habitats_extractor import HabitatsExtractor
from pyhabitats.image_loader import ImageLoader
from pyhabitats.preprocessing import ImageProcessor

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


from matplotlib.colors import ListedColormap
from scipy.optimize import linear_sum_assignment

HABITAT_CMAP = ListedColormap([
    "#E69F00",  
    "#56B4E9",  
    "#009E73",  
    "#CC79A7",  
    "#D55E00",  
    "#F0E442",  
    "#0072B2",  
])

def align_labels_to_gt(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Dopasowuje numery klastrów z pred do etykiet w gt (algorytm węgierski)."""
    pred_labels = [int(x) for x in np.unique(pred) if x > 0]
    gt_labels = [int(x) for x in np.unique(gt) if x > 0]

    overlap = np.zeros((len(pred_labels), len(gt_labels)), dtype=np.int64)
    for i, p_lbl in enumerate(pred_labels):
        for j, g_lbl in enumerate(gt_labels):
            overlap[i, j] = np.sum((pred == p_lbl) & (gt == g_lbl))

    row_ind, col_ind = linear_sum_assignment(-overlap)

    mapping = {}
    used_colors = set()
    for r, c in zip(row_ind, col_ind):
        mapping[pred_labels[r]] = gt_labels[c]
        used_colors.add(gt_labels[c])

    free_colors = [c for c in range(1, 8) if c not in used_colors]
    for p_lbl in pred_labels:
        if p_lbl not in mapping:
            mapping[p_lbl] = free_colors.pop(0)

    aligned = np.zeros_like(pred)
    for old_lbl, new_lbl in mapping.items():
        aligned[pred == old_lbl] = new_lbl
    return aligned

def _find_elbow_k(k_values: list[int], inertias: list[float]) -> int:
    x = np.array(k_values, dtype=np.float64)
    y = np.array(inertias, dtype=np.float64)

    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-12)

    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)

    pts = np.column_stack([x_norm, y_norm])
    diff = pts - p1
    cross = np.abs(line_vec[0] * diff[:, 1] - line_vec[1] * diff[:, 0])
    distances = cross / (line_len + 1e-12)
    return int(k_values[int(np.argmax(distances))])


def evaluate_pca_optimal_k(
    feat_img: np.ndarray,
    mask: np.ndarray,
    k_range: range = range(2, 8),
    n_refs: int = 5,
    pca_components: int | float = 3,
    random_state: int = 42,
) -> dict:
    n_features = feat_img.shape[-1] if feat_img.ndim > mask.ndim else 1
    X = feat_img[mask == 1].reshape(-1, n_features).astype(np.float64)

    pca = PCA(n_components=pca_components, random_state=random_state)
    X_pca = pca.fit_transform(X)

    k_list = list(k_range)
    inertias: list[float] = []
    silhouettes: list[float] = []
    gaps: list[float] = []
    gap_sks: list[float] = []

    rng = np.random.default_rng(random_state)
    mins = X_pca.min(axis=0)
    maxs = X_pca.max(axis=0)
    sample_size = min(len(X_pca), 5000)

    for k in k_list:
        km = KMeans(n_clusters=k, n_init=5, random_state=random_state)
        labels = km.fit_predict(X_pca)

        inertias.append(float(km.inertia_))

        sil = float(
            silhouette_score(
                X_pca, labels, sample_size=sample_size, random_state=random_state
            )
        )
        silhouettes.append(sil)

        ref_log_inertias = []
        for b in range(n_refs):
            X_ref = rng.uniform(mins, maxs, size=X_pca.shape)
            km_ref = KMeans(n_clusters=k, n_init=3, random_state=random_state + b)
            km_ref.fit(X_ref)
            ref_log_inertias.append(np.log(km_ref.inertia_ + 1e-12))

        mean_ref = float(np.mean(ref_log_inertias))
        sd_ref = float(np.std(ref_log_inertias))
        sk = sd_ref * np.sqrt(1.0 + 1.0 / n_refs)

        gaps.append(mean_ref - float(np.log(km.inertia_ + 1e-12)))
        gap_sks.append(float(sk))

    k_elbow = _find_elbow_k(k_list, inertias)
    k_silhouette = int(k_list[int(np.argmax(silhouettes))])

    k_gap = int(k_list[int(np.argmax(gaps))])
    for i in range(len(k_list) - 1):
        if gaps[i] >= gaps[i + 1] - gap_sks[i + 1]:
            k_gap = int(k_list[i])
            break

    k_consensus = int(np.round(np.median([k_elbow, k_silhouette, k_gap])))

    final_km = KMeans(n_clusters=k_consensus, n_init=10, random_state=random_state)
    final_labels = final_km.fit_predict(X_pca)
    habitats = np.zeros_like(mask, dtype=int)
    habitats[mask == 1] = final_labels + 1

    return {
        "n_pca_components": X_pca.shape[1],
        "k_list": k_list,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "gaps": gaps,
        "gap_sks": gap_sks,
        "k_elbow": k_elbow,
        "k_silhouette": k_silhouette,
        "k_gap": k_gap,
        "k_consensus": k_consensus,
        "habitats": habitats,
    }

def save_optimal_k_plot(pid: str, res: dict, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    k_list = res["k_list"]

    axes[0].plot(k_list, res["inertias"], marker="o")
    axes[0].axvline(res["k_elbow"], color="red", linestyle="--", label=f"k={res['k_elbow']}")
    axes[0].set_title("Elbow Method (Inertia)")
    axes[0].set_xlabel("k")
    axes[0].legend()

    axes[1].plot(k_list, res["silhouettes"], marker="o")
    axes[1].axvline(res["k_silhouette"], color="red", linestyle="--", label=f"k={res['k_silhouette']}")
    axes[1].set_title("Silhouette Analysis")
    axes[1].set_xlabel("k")
    axes[1].legend()

    axes[2].errorbar(k_list, res["gaps"], yerr=res["gap_sks"], marker="o", capsize=4)
    axes[2].axvline(res["k_gap"], color="red", linestyle="--", label=f"k={res['k_gap']}")
    axes[2].set_title("Gap Statistic")
    axes[2].set_xlabel("k")
    axes[2].legend()

    fig.suptitle(
        f"{pid} | PCA={res['n_pca_components']} komp. | Konsensus k={res['k_consensus']}"
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def load_brats_patient(
    patient_dir: Path,
    loader: ImageLoader,
    modalities: tuple[str, ...] = ("t1", "t1ce", "t2", "flair"),
    target_spacing: tuple[float, float, float] = (2.0, 2.0, 2.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seg_path = next(patient_dir.glob("*_seg.nii*"))
    gt = loader.load_image(str(seg_path), target_spacing=target_spacing, is_mask=False)
    gt = np.rint(gt).astype(np.int32)
    mask = (gt > 0).astype(np.uint8)

    channels = []
    for mod in modalities:
        mod_path = next(patient_dir.glob(f"*_{mod}.nii*"))
        img = loader.load_image(str(mod_path), target_spacing=target_spacing, is_mask=False)
        channels.append(img)

    image = np.stack(channels, axis=-1) if len(channels) > 1 else channels[0]
    return image, mask, gt


def save_patient_visualization(
    patient_id: str,
    image: np.ndarray,
    gt: np.ndarray,
    habitats_maps: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    z_slice = int(np.argmax(np.sum(gt > 0, axis=(1, 2))))
    bg_img = image[..., 1] if image.ndim == 4 else image

    ys, xs = np.where(bg_img[z_slice] > 0)
    pad = 5
    y0, y1 = max(0, ys.min() - pad), min(bg_img.shape[1], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(bg_img.shape[2], xs.max() + pad)

    bg_crop = bg_img[z_slice, y0:y1, x0:x1]
    gt_crop = gt[z_slice, y0:y1, x0:x1]

    n_cols = len(habitats_maps) + 2
    fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 3.5), facecolor="white")

    axes[0].imshow(bg_crop, cmap="gray")
    axes[0].set_title(f"{patient_id}\nT1ce (z={z_slice})", fontsize=10)
    axes[0].axis("off")

    axes[1].imshow(bg_crop, cmap="gray")
    gt_masked = np.ma.masked_where(gt_crop == 0, gt_crop)
    axes[1].imshow(gt_masked, cmap=HABITAT_CMAP, vmin=1, vmax=7, alpha=0.8, interpolation="nearest")
    axes[1].set_title("Ground Truth\n(BraTS)", fontsize=10)
    axes[1].axis("off")

    for ax, (name, h_map) in zip(axes[2:], habitats_maps.items()):
        h_aligned = align_labels_to_gt(h_map, gt)
        h_crop = h_aligned[z_slice, y0:y1, x0:x1]
        n_found = len(np.unique(h_map)) - 1
        h_masked = np.ma.masked_where(h_crop == 0, h_crop)

        ax.imshow(bg_crop, cmap="gray")
        ax.imshow(h_masked, cmap=HABITAT_CMAP, vmin=1, vmax=7, alpha=0.8, interpolation="nearest")
        ax.set_title(f"{name}\n(k={n_found})", fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def run_brats_benchmark(
    brats_root: Path,
    output_dir: Path,
    n_patients: int = 10,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "brats_results.csv"

    loader = ImageLoader()
    processor = ImageProcessor()
    extractor = HabitatsExtractor()

    all_patients = sorted(
        p for p in brats_root.iterdir()
        if p.is_dir() and p.name.startswith("BraTS20_Training_")
    )
    if not all_patients:
        raise FileNotFoundError(
            f"Nie znaleziono folderów 'BraTS20_Training_*' w: {brats_root}"
        )

    selected = all_patients[:n_patients]

    done_ids: set[str] = set()
    if output_csv.exists():
        done_ids = set(pd.read_csv(output_csv)["patient_id"].unique())

    configs = [
        ("kmeans", "silhouette"),
        ("kmeans", "calinski-harabasz"),
        ("gmm", "bic"),
    ]
    mw_features = [
        "firstorder_mean",
        "firstorder_entropy",
        "ngtdm_coarseness",
        "ngtdm_contrast",
        "ngtdm_busyness",
        "ngtdm_complexity",
        "ngtdm_strength",
    ]

    pbar = tqdm(selected, desc="BraTS benchmark")
    for idx, patient_dir in enumerate(pbar):
        pid = patient_dir.name
        if pid in done_ids:
            continue

        t0 = time.perf_counter()
        pbar.set_postfix_str(f"{pid} | wczytywanie")
        image, mask, gt = load_brats_patient(patient_dir, loader)
        roi_gt = gt[mask == 1]

        pbar.set_postfix_str(f"{pid} | moving_window")
        mw_raw = processor.moving_window(
            image, mask, window_size=3, features=mw_features, bins=16
        )

        mw_clipped = processor.clip(mw_raw, mask, clip_range=(0.01, 0.99), mode="quantile")
        variants = {
            "raw": image,
            "standardized": processor.standardize(image, mask),
            "mw_raw": mw_raw,
            "mw_standardized": processor.standardize(mw_clipped, mask),
            "mw_normalized": processor.normalize(mw_clipped, mask),
        }

        patient_records = []
        vis_maps: dict[str, np.ndarray] = {}

        pbar.set_postfix_str(f"{pid} | RobustNorm + PCA(3) + Elbow/Silhouette/Gap")
        img_clipped = processor.clip(image, mask, clip_range=(0.01, 0.99), mode="quantile")
        img_robust_norm = processor.normalize(img_clipped, mask, feature_range=(0.0, 1.0))

        pca_res = evaluate_pca_optimal_k(
            img_robust_norm,
            mask,
            k_range=range(2, 8),
            n_refs=5,
            pca_components=3,
            random_state=42,
        )
        patient_records.append(
            {
                "patient_id": pid,
                "roi_voxels": int(roi_gt.size),
                "preprocessing": "robust_norm_pca3",
                "algorithm": "kmeans",
                "criterion": "elbow+silhouette+gap",
                "best_k": pca_res["k_consensus"],
                "criterion_score": np.nan,
                "ari_vs_gt": round(
                    float(adjusted_rand_score(roi_gt, pca_res["habitats"][mask == 1])), 4
                ),
                "stability_ari": np.nan,
                "deterministic": True,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
        )

        if idx == 0:
            vis_maps["robust_pca3"] = pca_res["habitats"]
            save_optimal_k_plot(pid, pca_res, output_dir / f"{pid}_optimal_k.png")



        for var_name, feat_img in variants.items():
            for algo, crit in configs:
                pbar.set_postfix_str(f"{pid} | {var_name} | {algo}/{crit}")

                pred_42 = None
                try:
                    pred_42 = extractor.execute(
                        feat_img,
                        mask,
                        n_habitats=(2, 4),
                        algorithm=algo,
                        criterion=crit,
                        random_state=42,
                    )
                    best_k = int(extractor.scores["k"].iloc[0])
                    best_score = round(float(extractor.scores[crit].iloc[0]), 4)

                    pred_42_repeat = extractor.execute(
                        feat_img,
                        mask,
                        n_habitats=(2, 4),
                        algorithm=algo,
                        criterion=crit,
                        random_state=42,
                    )
                    is_deterministic = bool(np.array_equal(pred_42, pred_42_repeat))

                    pred_123 = extractor.execute(
                        feat_img,
                        mask,
                        n_habitats=(2, 4),
                        algorithm=algo,
                        criterion=crit,
                        random_state=123,
                    )

                    ari_vs_gt = round(
                        float(adjusted_rand_score(roi_gt, pred_42[mask == 1])), 4
                    )
                    stability_ari = round(
                        float(adjusted_rand_score(pred_42[mask == 1], pred_123[mask == 1])),
                        4,
                    )
                except ValueError:
                    best_k = np.nan
                    best_score = np.nan
                    ari_vs_gt = np.nan
                    stability_ari = np.nan
                    is_deterministic = False

                patient_records.append(
                    {
                        "patient_id": pid,
                        "roi_voxels": int(roi_gt.size),
                        "preprocessing": var_name,
                        "algorithm": algo,
                        "criterion": crit,
                        "best_k": best_k,
                        "criterion_score": best_score,
                        "ari_vs_gt": ari_vs_gt,
                        "stability_ari": stability_ari,
                        "deterministic": is_deterministic,
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                    }
                )

                if pred_42 is not None and idx == 0 and algo == "kmeans" and crit == "silhouette":
                    vis_maps[var_name] = pred_42

        df_patient = pd.DataFrame(patient_records)
        df_patient.to_csv(output_csv, mode="a", header=not output_csv.exists(), index=False)

        if idx == 0 and vis_maps:
            save_patient_visualization(
                pid, image, gt, vis_maps, output_dir / f"{pid}_comparison.png"
            )

    df_all = pd.read_csv(output_csv)
    summary = (
        df_all.groupby(["preprocessing", "algorithm", "criterion"])[
            ["best_k", "ari_vs_gt", "stability_ari"]
        ]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.to_csv(output_dir / "brats_summary.csv")
    print("\n=== PODSUMOWANIE (średnia i odchylenie standardowe) ===")
    print(summary.to_string())
    return df_all


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    run_brats_benchmark(
        brats_root=script_dir / "data",
        output_dir=script_dir / "results",
        n_patients=10,
    )