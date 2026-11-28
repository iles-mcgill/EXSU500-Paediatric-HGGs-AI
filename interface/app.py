"""EXSU 500 Group 19 - paediatric high-grade glioma segmentation demo.

Gradio app that runs the team's trained nnU-Net (3d_fullres, 100 epochs, fold 0)
on four co-registered MRI sequences and shows the segmentation, subregion
volumes, a voxel-wise tumour-probability map (confidence / interpretability)
and an uncertainty summary.

Course prototype for research and education only. Not a medical device.
"""
import os
import shutil
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
import gradio as gr
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get(
    "MODEL_DIR", APP_DIR / "model" / "nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres"))
CHECKPOINT = os.environ.get("CHECKPOINT", "checkpoint_final.pth")
# Test-time mirroring was ON for the reported test-set results. On GPU it is always on;
# on CPU it is off by default to keep run time acceptable (USE_MIRRORING=1 to switch on).
USE_MIRRORING = os.environ.get("USE_MIRRORING", "0") == "1"
EXAMPLES_DIR = APP_DIR / "examples"
REPO_URL = "https://github.com/iles-mcgill/EXSU500-Paediatric-HGGs-AI"

SEQUENCES = [("t1n", "T1 (native)"), ("t1c", "T1 contrast-enhanced"),
             ("t2w", "T2"), ("t2f", "T2-FLAIR")]  # nnU-Net channel order 0-3
LABELS = {1: ("ET", "Enhancing tumour", "#e41a1c"),
          2: ("NET", "Non-enhancing tumour", "#ffd92f"),
          3: ("CC", "Cystic component", "#377eb8"),
          4: ("ED", "Peritumoural oedema", "#4daf4a")}
SEG_CMAP = ListedColormap(["#00000000"] + [LABELS[k][2] for k in sorted(LABELS)])

NOTICE = (
    "**Course prototype for research and educational purposes only. "
    "This is NOT a medical device and must NOT be used for clinical diagnosis, "
    "treatment planning or any other clinical decision.**"
)

_predictor = None


# --------------------------------------------------------------------------- model
def get_predictor():
    """Load the trained nnU-Net once. Fails loudly if the model files are missing."""
    global _predictor
    if _predictor is not None:
        return _predictor
    if not (MODEL_DIR / "fold_0" / CHECKPOINT).is_file():
        raise gr.Error(
            f"Model files not found in {MODEL_DIR.name}/fold_0/{CHECKPOINT}. "
            "The app only runs the team's trained nnU-Net; it has no placeholder model.")
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True,
                                use_mirroring=USE_MIRRORING,
                                perform_everything_on_device=device.type == "cuda",
                                device=device, verbose=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(MODEL_DIR), use_folds=(0,),
                                                   checkpoint_name=CHECKPOINT)
    _predictor = predictor
    return predictor


try:  # Hugging Face ZeroGPU: a GPU is attached only while a decorated function runs
    import spaces
    _gpu = spaces.GPU(duration=120)
except Exception:  # noqa: BLE001 - plain CPU / local run
    def _gpu(fn):
        return fn

@_gpu
def _predict(img, props):
    """nnU-Net inference; uses a GPU (with test-time mirroring) whenever one is available."""
    import torch
    predictor = get_predictor()
    if torch.cuda.is_available():
        predictor.device = torch.device("cuda")
        predictor.perform_everything_on_device = True
        predictor.use_mirroring = True  # same setting as the reported test results
        device = "GPU"
    else:
        predictor.device = torch.device("cpu")
        predictor.perform_everything_on_device = False
        predictor.use_mirroring = USE_MIRRORING
        device = "CPU"
    seg, probs = predictor.predict_single_npy_array(img, props, None, None, True)
    # returned (not stored in globals): on ZeroGPU this function runs in a separate process
    return seg, probs, device, bool(predictor.use_mirroring)


# --------------------------------------------------------------------------- input checks
def _path(f):
    """Gradio may pass a str path or a file object depending on version."""
    if f is None:
        return None
    if isinstance(f, (str, os.PathLike)):
        return os.fspath(f)
    return getattr(f, "name", None)


def validate_inputs(paths):
    """Return a list of four readable, matching 3-D NIfTI paths or raise gr.Error."""
    missing = [name for (_, name), p in zip(SEQUENCES, paths) if not p]
    if missing:
        raise gr.Error("Please upload all four sequences. Missing: " + ", ".join(missing) + ".")
    ref = None
    for (_, name), p in zip(SEQUENCES, paths):
        if not (p.endswith(".nii.gz") or p.endswith(".nii")):
            raise gr.Error(f"{name}: expected a NIfTI file (.nii or .nii.gz).")
        try:
            img = sitk.ReadImage(p)
        except Exception:  # noqa: BLE001 - any read error is an invalid input
            raise gr.Error(f"{name}: the file could not be read as a NIfTI image.")
        if img.GetDimension() != 3 or img.GetNumberOfComponentsPerPixel() != 1:
            raise gr.Error(f"{name}: expected a single 3-D volume.")
        arr = sitk.GetArrayViewFromImage(img)
        if not np.isfinite(arr).all() or float(arr.max()) == float(arr.min()):
            raise gr.Error(f"{name}: the image is empty or contains invalid values.")
        if ref is None:
            ref = img
        elif (img.GetSize() != ref.GetSize()
              or not np.allclose(img.GetSpacing(), ref.GetSpacing(), atol=1e-3)
              or not np.allclose(img.GetOrigin(), ref.GetOrigin(), atol=1e-2)
              or not np.allclose(img.GetDirection(), ref.GetDirection(), atol=1e-3)):
            raise gr.Error(f"{name}: size or geometry differs from the other sequences. "
                           "All four sequences must be co-registered on the same grid.")
    return list(paths)


# --------------------------------------------------------------------------- inference
def segment(paths):
    """Run nnU-Net. Returns FLAIR, segmentation and tumour probability on an LPS grid."""
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

    get_predictor()
    img, props = SimpleITKIO().read_images(paths)
    seg, probs, device, mirroring = _predict(img, props)
    p_tumour = 1.0 - probs[0]  # probability that a voxel belongs to any tumour label

    st = props["sitk_stuff"]

    def to_lps(arr, pixel_type):
        im = sitk.GetImageFromArray(arr.astype(pixel_type))
        im.SetSpacing(st["spacing"]); im.SetOrigin(st["origin"]); im.SetDirection(st["direction"])
        return sitk.DICOMOrient(im, "LPS")  # consistent radiological display

    flair = to_lps(img[3], np.float32)
    seg_img = to_lps(seg, np.uint8)
    prob_img = to_lps(p_tumour, np.float32)
    return seg, props, flair, seg_img, prob_img, device, mirroring


def volumes_table(seg_arr, spacing):
    voxel_cm3 = float(np.prod(spacing)) / 1000.0
    rows = [["Whole tumour (WT)", f"{(seg_arr > 0).sum() * voxel_cm3:.1f}"],
            ["Tumour core (ET+NET+CC)", f"{np.isin(seg_arr, [1, 2, 3]).sum() * voxel_cm3:.1f}"]]
    for k, (abbr, name, _) in LABELS.items():
        rows.append([f"{name} ({abbr})", f"{(seg_arr == k).sum() * voxel_cm3:.1f}"])
    return rows


def confidence_summary(seg_arr, prob_arr, spacing):
    voxel_cm3 = float(np.prod(spacing)) / 1000.0
    wt = seg_arr > 0
    uncertain = ((prob_arr > 0.25) & (prob_arr < 0.75)).sum() * voxel_cm3
    if not wt.any():
        return ("No tumour was predicted. Maximum voxel tumour probability: "
                f"{prob_arr.max():.2f}. Uncertain volume (probability 0.25-0.75): {uncertain:.1f} cm³.")
    mean_p = float(prob_arr[wt].mean())
    high = float((prob_arr[wt] >= 0.9).mean())
    return (f"Mean tumour probability inside the predicted whole tumour: **{mean_p:.2f}**. "
            f"{high:.0%} of predicted tumour voxels have probability ≥ 0.90. "
            f"Uncertain volume (probability 0.25-0.75): **{uncertain:.1f} cm³**. "
            "Probabilities are the model's softmax outputs and are not calibrated; "
            "a high value is not a guarantee of correctness.")


# --------------------------------------------------------------------------- figures
def _slices(vol, idx):
    """Axial, coronal, sagittal slices of an LPS array (z, y, x) through idx=(z, y, x)."""
    z, y, x = idx
    return [vol[z], np.flipud(vol[:, y, :]), np.flipud(vol[:, :, x])]


def _aspects(spacing):
    sx, sy, sz = spacing
    return [sy / sx, sz / sx, sz / sy]


def _centre(seg):
    if (seg > 0).any():
        return tuple(int(np.argmax((seg > 0).sum(axis=a))) for a in [(1, 2), (0, 2), (0, 1)])
    return tuple(s // 2 for s in seg.shape)


def _window(arr):
    nz = arr[arr > 0]
    lo, hi = (np.percentile(nz, [1, 99]) if nz.size else (arr.min(), arr.max() + 1))
    return float(lo), float(hi)


def figure_overview(flair, seg, prob, spacing, title):
    idx = _centre(seg)
    lo, hi = _window(flair)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2), facecolor="black")
    names = ["Axial", "Coronal", "Sagittal"]
    for col, (f_sl, s_sl, p_sl, asp) in enumerate(zip(_slices(flair, idx), _slices(seg, idx),
                                                     _slices(prob, idx), _aspects(spacing))):
        ax = axes[0, col]
        ax.imshow(f_sl, cmap="gray", vmin=lo, vmax=hi, aspect=asp, interpolation="nearest")
        ax.imshow(np.ma.masked_equal(s_sl, 0), cmap=SEG_CMAP, vmin=0, vmax=4, alpha=0.55,
                  aspect=asp, interpolation="nearest")
        ax.set_title(f"{names[col]}: segmentation", color="white", fontsize=10)
        ax = axes[1, col]
        ax.imshow(f_sl, cmap="gray", vmin=lo, vmax=hi, aspect=asp, interpolation="nearest")
        im = ax.imshow(np.ma.masked_less(p_sl, 0.05), cmap="inferno", vmin=0, vmax=1, alpha=0.7,
                       aspect=asp, interpolation="nearest")
        ax.set_title(f"{names[col]}: tumour probability", color="white", fontsize=10)
    for ax in axes.ravel():
        ax.axis("off")
    handles = [Patch(color=c, label=f"{n} ({a})") for a, n, c in LABELS.values()]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               labelcolor="white", fontsize=9, bbox_to_anchor=(0.5, 0.995))
    cbar = fig.colorbar(im, ax=axes[1, :].tolist(), fraction=0.025, pad=0.01)
    cbar.ax.tick_params(colors="white", labelsize=8)
    fig.suptitle(title, color="white", fontsize=9, y=0.02)
    fig.subplots_adjust(top=0.9, bottom=0.05, left=0.01, right=0.93, wspace=0.03, hspace=0.12)
    return fig


def figure_axial(flair, seg, prob, spacing, z, show_prob):
    lo, hi = _window(flair)
    asp = _aspects(spacing)[0]
    fig, ax = plt.subplots(figsize=(5.5, 5.5), facecolor="black")
    ax.imshow(flair[z], cmap="gray", vmin=lo, vmax=hi, aspect=asp, interpolation="nearest")
    if show_prob:
        ax.imshow(np.ma.masked_less(prob[z], 0.05), cmap="inferno", vmin=0, vmax=1, alpha=0.7,
                  aspect=asp, interpolation="nearest")
    else:
        ax.imshow(np.ma.masked_equal(seg[z], 0), cmap=SEG_CMAP, vmin=0, vmax=4, alpha=0.55,
                  aspect=asp, interpolation="nearest")
    ax.set_title(f"Axial slice {z}", color="white", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- handlers
def _dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def run(f1, f2, f3, f4, reference_path=None, label="uploaded case"):
    paths = validate_inputs([_path(f) for f in (f1, f2, f3, f4)])
    t0 = time.time()
    try:
        seg, props, flair_img, seg_img, prob_img, device, mirroring = segment(paths)
    except gr.Error:
        raise
    except Exception as exc:  # noqa: BLE001 - never crash the app on a bad case
        raise gr.Error(f"Segmentation failed: {exc}")
    elapsed = time.time() - t0

    spacing = flair_img.GetSpacing()
    flair = sitk.GetArrayFromImage(flair_img)
    seg_lps = sitk.GetArrayFromImage(seg_img)
    prob = sitk.GetArrayFromImage(prob_img)

    out_dir = Path(tempfile.mkdtemp())
    out_path = out_dir / "predicted_segmentation.nii.gz"
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    SimpleITKIO().write_seg(seg, str(out_path), props)

    info = (f"Segmentation of the {label} took {elapsed:.0f} s on {device} "
            f"(test-time mirroring {'on' if mirroring else 'off'}).")
    if reference_path and Path(reference_path).is_file():
        ref = sitk.GetArrayFromImage(sitk.DICOMOrient(sitk.ReadImage(reference_path), "LPS"))
        if ref.shape == seg_lps.shape:
            info += (f" Agreement with the expert reference mask: WT Dice "
                     f"{_dice(ref > 0, seg_lps > 0):.3f}.")

    title = "nnU-Net (3D full resolution, trained on BraTS-PEDs). Not for clinical use."
    overview = figure_overview(flair, seg_lps, prob, spacing, title)
    z0 = _centre(seg_lps)[0]
    axial = figure_axial(flair, seg_lps, prob, spacing, z0, False)
    state = {"flair": flair, "seg": seg_lps, "prob": prob, "spacing": spacing}
    return (info, overview, volumes_table(seg_lps, spacing),
            confidence_summary(seg_lps, prob, spacing),
            gr.update(minimum=0, maximum=flair.shape[0] - 1, value=z0, interactive=True),
            axial, str(out_path), state)


def update_axial(state, z, view):
    if not state:
        return None
    z = int(min(max(z, 0), state["flair"].shape[0] - 1))
    return figure_axial(state["flair"], state["seg"], state["prob"], state["spacing"], z,
                        view == "Tumour probability")


def find_example():
    """Return (four sequence paths, reference mask path or None) for the bundled case."""
    if not EXAMPLES_DIR.is_dir():
        return None, None
    for case in sorted(p for p in EXAMPLES_DIR.iterdir() if p.is_dir()):
        files = [next(iter(sorted(case.glob(f"*-{key}.nii*"))), None) for key, _ in SEQUENCES]
        if all(files):
            ref = next(iter(sorted(case.glob("*-seg.nii*"))), None)
            return [str(f) for f in files], (str(ref) if ref else None)
    return None, None


def run_example():
    files, ref = find_example()
    if not files:
        raise gr.Error("No example case is bundled with this deployment.")
    case = Path(files[0]).parent.name
    # copy so that Gradio serves nothing from the app folder itself
    tmp = Path(tempfile.mkdtemp())
    local = [str(shutil.copy(f, tmp / Path(f).name)) for f in files]
    return run(*local, reference_path=ref, label=f"example case {case}")


# --------------------------------------------------------------------------- layout
CSS = """
#notice {background:#7f1d1d; color:#fff; padding:12px 16px; border-radius:8px;
         position:sticky; top:0; z-index:1000;}
#notice p, #notice strong {color:#fff !important; margin:0;}
"""

with gr.Blocks(title="Paediatric HGG segmentation (course prototype)") as demo:
    gr.Markdown(NOTICE, elem_id="notice")
    gr.Markdown(
        "# Paediatric high-grade glioma segmentation\n"
        "EXSU 500 (McGill) team project, Group 19. Upload the four co-registered MRI sequences "
        "of one patient (BraTS-style preprocessing: same 3-D grid, 1 mm, skull and face as in "
        "BraTS-PEDs), or run the bundled example case. The model returns the tumour "
        "segmentation (ET, NET, CC, ED), subregion volumes and a voxel-wise tumour-probability "
        "map. One case takes under a minute on GPU and several minutes on CPU.")
    with gr.Row():
        with gr.Column(scale=1):
            files = [gr.File(label=f"{name} (*-{key}.nii.gz)", file_types=[".nii", ".gz"],
                             type="filepath") for key, name in SEQUENCES]
            with gr.Row():
                btn = gr.Button("Segment uploaded case", variant="primary")
                btn_ex = gr.Button("Run example case")
            info = gr.Markdown()
            vols = gr.Dataframe(headers=["Region", "Predicted volume (cm³)"],
                                label="Predicted volumes", interactive=False)
            conf = gr.Markdown()
            download = gr.File(label="Predicted segmentation (NIfTI, BraTS labels 1-4)")
        with gr.Column(scale=2):
            overview = gr.Plot(label="Segmentation and tumour probability through the tumour centre", show_label=False)
            with gr.Row():
                z = gr.Slider(0, 154, step=1, value=77, label="Axial slice", interactive=False)
                view = gr.Radio(["Segmentation", "Tumour probability"], value="Segmentation",
                                label="Overlay")
            axial = gr.Plot(label="Browse axial slices", show_label=False)
    state = gr.State()
    gr.Markdown(
        "### About this model\n"
        "nnU-Net v2, 3D full-resolution configuration, trained for 100 epochs on 179 patients "
        "from the BraTS-PEDs training cohort (39 further patients held out for validation, "
        "final checkpoint used). On our 39 "
        "held-out internal test patients the mean whole-tumour Dice was 0.863 (median 0.933); "
        "it failed completely on 2 of 39 patients, and subregion accuracy is substantially "
        "lower. Probabilities are not calibrated. Not validated on other hospitals, scanners, "
        "post-treatment scans or adults.\n\n"
        "Training data: BraTS-PEDs, The Cancer Imaging Archive, CC BY 4.0, "
        "doi:10.7937/DX5C-TJ86. Code, model card and evaluation: "
        f"[{REPO_URL}]({REPO_URL}).")
    gr.Markdown(NOTICE)

    outputs = [info, overview, vols, conf, z, axial, download, state]
    btn.click(run, inputs=files, outputs=outputs)
    btn_ex.click(run_example, inputs=None, outputs=outputs)
    z.release(update_axial, inputs=[state, z, view], outputs=axial)
    view.change(update_axial, inputs=[state, z, view], outputs=axial)

if __name__ == "__main__":
    demo.queue(max_size=8).launch(css=CSS, max_file_size="200mb", show_error=True)
