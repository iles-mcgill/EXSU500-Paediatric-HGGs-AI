"""EXSU 500 Group 19 - paediatric high-grade glioma segmentation demo (v2).

Gradio app that runs the team's trained nnU-Net (3d_fullres, 100 epochs, fold 0)
on four co-registered MRI sequences and shows:
  - an interactive slice viewer (plane, sequence, overlay, opacity),
  - the segmentation, a voxel-wise tumour-probability map and, for bundled
    example cases, an error map against the expert reference,
  - an interactive 3-D model of the predicted tumour subregions,
  - subregion volumes, a confidence summary and the predicted mask for download.

Course prototype for research and education only. Not a medical device.
"""
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import gradio as gr
from matplotlib import colormaps
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get(
    "MODEL_DIR", APP_DIR / "model" / "nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres"))
CHECKPOINT = os.environ.get("CHECKPOINT", "checkpoint_final.pth")
# Test-time mirroring was ON for the reported test-set results. On GPU it is always on;
# on CPU it is off by default to keep run time acceptable (USE_MIRRORING=1 to switch on).
USE_MIRRORING = os.environ.get("USE_MIRRORING", "0") == "1"
EXAMPLES_DIR = APP_DIR / "examples"
REPO_URL = "https://github.com/iles-mcgill/EXSU500-Paediatric-HGGs-AI"

SEQUENCES = [("t1n", "T1"), ("t1c", "T1 contrast"), ("t2w", "T2"), ("t2f", "T2-FLAIR")]
SEQ_PATTERNS = {  # BraTS 2023+ names first, then common older BraTS names
    "t1n": [r"t1n", r"(?<![a-z])t1(?![a-z0-9])", r"t1native"],
    "t1c": [r"t1c", r"t1ce", r"t1gd", r"t1post"],
    "t2w": [r"t2w", r"(?<![a-z])t2(?![a-z0-9])"],
    "t2f": [r"t2f", r"flair"],
}
LABELS = {1: ("ET", "Enhancing tumour", (228, 26, 28)),
          2: ("NET", "Non-enhancing tumour", (255, 217, 47)),
          3: ("CC", "Cystic component", (55, 126, 184)),
          4: ("ED", "Peritumoural oedema", (77, 175, 74))}
ERR_COLOURS = {"tp": (77, 175, 74), "fp": (228, 26, 28), "fn": (55, 126, 184)}
PLANES = ["Axial", "Coronal", "Sagittal"]
OVERLAYS = ["Segmentation", "Tumour probability", "Error vs expert (examples only)", "None"]

NOTICE_HTML = (
    "<div id='notice'>&#9888;&#65039; <b>Course prototype for research and educational purposes "
    "only.</b> This is <b>NOT a medical device</b> and must <b>NOT</b> be used for clinical "
    "diagnosis, treatment planning or any other clinical decision.</div>")

_predictor = None


# =========================================================================== model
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


# =========================================================================== inputs
def _path(f):
    """Gradio may pass a str path or a file object depending on version."""
    if f is None:
        return None
    if isinstance(f, (str, os.PathLike)):
        return os.fspath(f)
    return getattr(f, "name", None)


def assign_sequences(files):
    """Map up to four uploaded files to T1 / T1c / T2 / FLAIR from their file names."""
    paths = [p for p in (_path(f) for f in (files or [])) if p]
    if len(paths) != 4:
        raise gr.Error(f"Please upload exactly four NIfTI files (one per sequence); got {len(paths)}.")
    found = {}
    for key, pats in SEQ_PATTERNS.items():
        for pat in pats:
            hits = [p for p in paths if p not in found.values()
                    and re.search(pat, Path(p).name.lower().replace("-", "_").replace(".nii", ""))]
            if len(hits) == 1:
                found[key] = hits[0]
                break
    if len(found) != 4:
        raise gr.Error("Could not tell which file is which sequence. Please name the files with "
                       "-t1n, -t1c, -t2w and -t2f (BraTS-PEDs naming), e.g. "
                       "BraTS-PED-00122-000-t2f.nii.gz.")
    return [found[k] for k, _ in SEQUENCES]


def validate_inputs(paths):
    """Return a list of four readable, matching 3-D NIfTI paths or raise gr.Error."""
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


# =========================================================================== inference
def _lps(arr, st, pixel_type):
    im = sitk.GetImageFromArray(arr.astype(pixel_type))
    im.SetSpacing(st["spacing"]); im.SetOrigin(st["origin"]); im.SetDirection(st["direction"])
    return sitk.GetArrayFromImage(sitk.DICOMOrient(im, "LPS"))  # radiological display


def segment(paths):
    """Run nnU-Net; return everything the viewer needs on a common LPS grid."""
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

    get_predictor()
    img, props = SimpleITKIO().read_images(paths)
    seg, probs, device, mirroring = _predict(img, props)
    st = props["sitk_stuff"]
    oriented = sitk.DICOMOrient(sitk.ReadImage(paths[3]), "LPS")
    spacing = oriented.GetSpacing()  # (x, y, z) after re-orientation
    vols = {key: _lps(img[i], st, np.float32) for i, (key, _) in enumerate(SEQUENCES)}
    return dict(seg_raw=seg, props=props, vols=vols,
                seg=_lps(seg, st, np.uint8), prob=_lps(1.0 - probs[0], st, np.float32),
                spacing=spacing, device=device, mirroring=mirroring)


# =========================================================================== numbers
def volumes(seg, spacing):
    v = float(np.prod(spacing)) / 1000.0
    out = {"WT": (seg > 0).sum() * v, "TC": np.isin(seg, [1, 2, 3]).sum() * v}
    out.update({LABELS[k][0]: (seg == k).sum() * v for k in LABELS})
    return out


def _dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def volume_rows(vol, ref_vol=None):
    names = [("WT", "Whole tumour"), ("TC", "Tumour core (ET+NET+CC)")] + \
            [(a, n) for a, n, _ in LABELS.values()]
    rows = []
    for abbr, name in names:
        row = [f"{name} ({abbr})" if abbr not in ("TC",) else name, f"{vol[abbr]:.1f}"]
        if ref_vol is not None:
            row.append(f"{ref_vol[abbr]:.1f}")
        rows.append(row)
    return rows


def summary_cards(vol, prob, seg, elapsed, device, mirroring, dice=None):
    wt = seg > 0
    mean_p = float(prob[wt].mean()) if wt.any() else 0.0
    unc = ((prob > 0.25) & (prob < 0.75)).sum() * 1e-3  # 1 mm voxels
    cards = [("Whole tumour", f"{vol['WT']:.1f}", "cm³ predicted"),
             ("Mean confidence", f"{mean_p:.2f}", "inside predicted tumour"),
             ("Uncertain volume", f"{unc:.1f}", "cm³ with probability 0.25-0.75"),
             ("Run time", f"{elapsed:.0f} s", f"{device}, mirroring {'on' if mirroring else 'off'}")]
    if dice is not None:
        cards.insert(1, ("Dice vs expert", f"{dice:.3f}", "whole tumour, this case"))
    html = "".join(f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div>"
                   f"<div class='s'>{s}</div></div>" for k, v, s in cards)
    return f"<div class='cards'>{html}</div>"


# =========================================================================== rendering
def _slice(vol, plane, i):
    if plane == "Axial":
        return vol[i]
    if plane == "Coronal":
        return np.flipud(vol[:, i, :])
    return np.flipud(vol[:, :, i])


def _plane_len(shape, plane):
    return {"Axial": shape[0], "Coronal": shape[1], "Sagittal": shape[2]}[plane]


def _centre(seg):
    if (seg > 0).any():
        return {p: int(np.argmax((seg > 0).sum(axis=a)))
                for p, a in zip(PLANES, [(1, 2), (0, 2), (0, 1)])}
    return {p: s // 2 for p, s in zip(PLANES, seg.shape)}


def _gray(sl, lo, hi):
    g = np.clip((sl - lo) / max(hi - lo, 1e-6), 0, 1)
    return np.repeat((g * 255).astype(np.uint8)[..., None], 3, axis=2)


def render(state, plane, idx, seq_name, overlay, opacity):
    """Return an RGB slice with the chosen overlay, scaled for display."""
    if not state:
        return None
    key = dict((n, k) for k, n in SEQUENCES)[seq_name]
    vol, seg, prob, ref = state["vols"][key], state["seg"], state["prob"], state.get("ref")
    n = _plane_len(seg.shape, plane)
    i = int(min(max(int(idx), 0), n - 1))
    lo, hi = state["win"][key]
    rgb = _gray(_slice(vol, plane, i), lo, hi).astype(np.float32)
    a = float(opacity)
    if overlay == "Segmentation":
        s = _slice(seg, plane, i)
        for k, (_, _, col) in LABELS.items():
            m = s == k
            rgb[m] = (1 - a) * rgb[m] + a * np.array(col)
    elif overlay == "Tumour probability":
        p = _slice(prob, plane, i)
        col = colormaps["inferno"](p)[..., :3] * 255
        w = (a * np.clip(p, 0, 1))[..., None] * (p > 0.05)[..., None]
        rgb = (1 - w) * rgb + w * col
    elif overlay.startswith("Error"):
        if ref is None:
            raise gr.Error("The error map needs the expert mask, which is only available "
                           "for the bundled example cases.")
        s, r = _slice(seg, plane, i) > 0, _slice(ref, plane, i) > 0
        for m, col in [(s & r, ERR_COLOURS["tp"]), (s & ~r, ERR_COLOURS["fp"]),
                       (~s & r, ERR_COLOURS["fn"])]:
            rgb[m] = (1 - a) * rgb[m] + a * np.array(col)
    img = Image.fromarray(rgb.clip(0, 255).astype(np.uint8))
    sx, sy, sz = state["spacing"]
    h_mm = {"Axial": sy, "Coronal": sz, "Sagittal": sz}[plane] * img.height
    w_mm = {"Axial": sx, "Coronal": sx, "Sagittal": sy}[plane] * img.width
    scale = 560 / max(h_mm, w_mm)
    return img.resize((max(1, int(w_mm * scale)), max(1, int(h_mm * scale))), Image.NEAREST)


def legend_html(overlay):
    if overlay == "Segmentation":
        items = [(c, f"{n} ({a})") for a, n, c in LABELS.values()]
    elif overlay.startswith("Error"):
        items = [(ERR_COLOURS["tp"], "Correct (true positive)"),
                 (ERR_COLOURS["fp"], "False positive"), (ERR_COLOURS["fn"], "Missed (false negative)")]
    elif overlay == "Tumour probability":
        return ("<div class='legend'><span class='grad'></span> tumour probability 0 &rarr; 1 "
                "(softmax output, not calibrated)</div>")
    else:
        return ""
    return "<div class='legend'>" + "".join(
        f"<span><i style='background:rgb{c}'></i>{t}</span>" for c, t in items) + "</div>"


def mesh_glb(seg, flair, spacing):
    """Export the predicted subregions (inside a faint head outline) as a .glb mesh."""
    import trimesh
    from skimage import filters, measure

    sz, sy, sx = spacing[2], spacing[1], spacing[0]
    scene = trimesh.Scene()

    def add(mask, rgb, alpha, step, name):
        if mask.sum() < 30:
            return
        verts, faces, _, _ = measure.marching_cubes(mask.astype(np.float32), 0.5,
                                                    spacing=(sz, sy, sx), step_size=step)
        # array axes (z, y, x) in LPS -> display (x = left, y = superior, z = anterior)
        v = np.c_[verts[:, 2], verts[:, 0], -verts[:, 1]]
        m = trimesh.Trimesh(v, faces[:, ::-1], process=False)
        mat = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[c / 255 for c in rgb] + [alpha], metallicFactor=0.0,
            roughnessFactor=0.7, alphaMode="BLEND" if alpha < 1 else "OPAQUE", doubleSided=True)
        m.visual = trimesh.visual.TextureVisuals(material=mat)
        scene.add_geometry(m, node_name=name)

    nz = flair[flair > 0]
    if nz.size:  # smooth head outline for orientation only
        smooth = filters.gaussian(flair.astype(np.float32), sigma=2)
        add(smooth > np.percentile(nz, 20), (190, 195, 215), 0.10, 3, "head")
    alphas = {1: 1.0, 2: 0.55, 3: 1.0, 4: 0.30}  # oedema/NET see-through so inner parts show
    for k, (abbr, _, col) in LABELS.items():
        add(seg == k, col, alphas[k], 1, abbr)
    if not scene.geometry:
        return None
    out = Path(tempfile.mkdtemp()) / "tumour_3d.glb"
    scene.export(out)
    return str(out)


# =========================================================================== handlers
def _window(vol):
    nz = vol[vol > 0]
    return (float(np.percentile(nz, 1)), float(np.percentile(nz, 99))) if nz.size else (0.0, 1.0)


def _run(paths, reference_path=None, label="uploaded case"):
    paths = validate_inputs(paths)
    t0 = time.time()
    try:
        r = segment(paths)
    except gr.Error:
        raise
    except Exception as exc:  # noqa: BLE001 - never crash the app on a bad case
        raise gr.Error(f"Segmentation failed: {exc}")
    elapsed = time.time() - t0

    ref = None
    if reference_path and Path(reference_path).is_file():
        ref = sitk.GetArrayFromImage(sitk.DICOMOrient(sitk.ReadImage(reference_path), "LPS"))
        ref = ref if ref.shape == r["seg"].shape else None

    out_dir = Path(tempfile.mkdtemp())
    out_path = out_dir / "predicted_segmentation.nii.gz"
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    SimpleITKIO().write_seg(r["seg_raw"], str(out_path), r["props"])

    vol = volumes(r["seg"], r["spacing"])
    ref_vol = volumes(ref, r["spacing"]) if ref is not None else None
    dice = _dice(ref > 0, r["seg"] > 0) if ref is not None else None
    state = {"vols": r["vols"], "seg": r["seg"], "prob": r["prob"], "ref": ref,
             "spacing": r["spacing"], "win": {k: _window(v) for k, v in r["vols"].items()},
             "centre": _centre(r["seg"])}
    try:
        glb = mesh_glb(r["seg"], r["vols"]["t2f"], r["spacing"])
    except Exception:  # noqa: BLE001 - the 3-D view is optional
        glb = None

    headers = ["Region", "Model, cm³"] + (["Expert, cm³"] if ref is not None else [])
    plane, overlay = "Axial", "Segmentation"
    z0 = state["centre"][plane]
    status = (f"**{label}** segmented in {elapsed:.0f} s on {r['device']} "
              f"(test-time mirroring {'on' if r['mirroring'] else 'off'}).")
    return (status,
            summary_cards(vol, r["prob"], r["seg"], elapsed, r["device"], r["mirroring"], dice),
            gr.update(value=volume_rows(vol, ref_vol), headers=headers),
            gr.update(value=plane), gr.update(value="T2-FLAIR"), gr.update(value=overlay),
            gr.update(minimum=0, maximum=_plane_len(r["seg"].shape, plane) - 1, value=z0,
                      interactive=True),
            render(state, plane, z0, "T2-FLAIR", overlay, 0.5), legend_html(overlay),
            glb, [str(out_path)] + ([glb] if glb else []), state)


def run_upload(files):
    return _run(assign_sequences(files))


def example_choices():
    if not EXAMPLES_DIR.is_dir():
        return []
    return [p.name for p in sorted(EXAMPLES_DIR.iterdir())
            if p.is_dir() and all(any(p.glob(f"*-{k}.nii*")) for k, _ in SEQUENCES)]


def run_example(case):
    if not case:
        raise gr.Error("No example case is bundled with this deployment.")
    d = EXAMPLES_DIR / case
    files = [str(next(iter(sorted(d.glob(f"*-{k}.nii*"))))) for k, _ in SEQUENCES]
    ref = next(iter(sorted(d.glob("*-seg.nii*"))), None)
    tmp = Path(tempfile.mkdtemp())  # copy so nothing is served from the app folder
    local = [str(shutil.copy(f, tmp / Path(f).name)) for f in files]
    return _run(local, reference_path=str(ref) if ref else None,
                label=f"Example {case} (internal test set, not seen in training)")


def on_plane(state, plane, seq, overlay, opacity):
    if not state:
        return gr.update(), None
    i = state["centre"][plane]
    return (gr.update(minimum=0, maximum=_plane_len(state["seg"].shape, plane) - 1, value=i),
            render(state, plane, i, seq, overlay, opacity))


def on_view(state, plane, idx, seq, overlay, opacity):
    return render(state, plane, idx, seq, overlay, opacity), legend_html(overlay)


# =========================================================================== layout
CSS = """
#notice {background:#7f1d1d; color:#fff; padding:10px 16px; border-radius:10px;
         font-size:14px; position:sticky; top:0; z-index:1000;}
#notice b, .notice2 b {color:#fff !important;}
#hero {background:linear-gradient(120deg,#1e1b4b 0%,#312e81 55%,#7c2d12 100%); color:#fff;
       border-radius:16px; padding:22px 26px;}
#hero h1 {margin:0 0 6px 0; font-size:28px; color:#fff;}
#hero p {margin:0; opacity:.9; color:#fff;}
.badges {margin-top:12px; display:flex; flex-wrap:wrap; gap:8px;}
.badges span {background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25);
              padding:3px 10px; border-radius:999px; font-size:12.5px; color:#fff;}
.cards {display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr)); gap:10px;}
.card {border:1px solid var(--border-color-primary); border-radius:12px; padding:12px 14px;
       background:var(--block-background-fill);}
.card .k {font-size:12px; opacity:.75; text-transform:uppercase; letter-spacing:.04em;}
.card .v {font-size:26px; font-weight:700; margin:2px 0;}
.card .s {font-size:12px; opacity:.7;}
.legend {display:flex; flex-wrap:wrap; gap:14px; font-size:13px; padding:4px 2px;}
.legend i {display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px;
           vertical-align:-1px;}
.legend .grad {display:inline-block; width:90px; height:10px; border-radius:3px;
               background:linear-gradient(90deg,#000004,#781c6d,#ed6925,#fcffa4);}
footer {display:none !important;}
"""

HERO = f"""
<div id='hero'>
  <h1>&#129504; Paediatric high-grade glioma segmentation</h1>
  <p>Upload the four MRI sequences of one patient, or pick an example, and our nnU-Net outlines
  the tumour and its subregions in 3-D.</p>
  <div class='badges'><span>nnU-Net v2 &middot; 3D full resolution</span>
  <span>Trained on BraTS-PEDs (179 patients)</span>
  <span>Internal test: mean WT Dice 0.863 (n = 39)</span>
  <span>EXSU 500 &middot; McGill &middot; Group 19</span></div>
</div>"""

ABOUT = f"""
### What the model does
nnU-Net v2, 3D full-resolution configuration, trained for 100 epochs on 179 patients from the
BraTS-PEDs training cohort (39 further patients held out for validation; final checkpoint used).
Input: T1, T1 contrast-enhanced, T2 and T2-FLAIR, co-registered on one 1 mm grid as in BraTS-PEDs.
Output: whole tumour and four subregions (enhancing tumour, non-enhancing tumour, cystic component,
peritumoural oedema) with a voxel-wise probability.

### How well it works (39 held-out internal test patients)
| Model | Mean WT Dice [95% CI] | Median WT Dice |
|---|---|---|
| nnU-Net | 0.863 [0.776-0.924] | 0.933 |
| Random forest | 0.459 [0.357-0.553] | 0.446 |
| T2-FLAIR threshold | 0.256 [0.152-0.361] | 0.000 |

nnU-Net failed completely (Dice 0) on 2 of 39 patients, and accuracy for the subregions,
especially enhancing tumour, cyst and oedema, is substantially lower than for the whole tumour.

### Limitations and intended use
- Course prototype for teaching and research only. **Not a medical device, not for clinical use.**
- Trained and tested on one public, mostly U.S. dataset of pre-treatment scans; not validated on
  other hospitals, scanners, post-treatment scans or adults.
- Probabilities are softmax outputs and are **not calibrated**; a confident prediction can be wrong.
- Every output must be reviewed by a qualified expert.

### Data and code
Training data: BraTS-PEDs, The Cancer Imaging Archive, CC BY 4.0, doi:10.7937/DX5C-TJ86.
Example cases are from the same collection (internal test set). Code, model card and evaluation:
[{REPO_URL}]({REPO_URL}).
Team: I. Aguilar-Valdez, S. Gill, I. Ousmer, A. Tlemussov.
"""

HOWTO = """
1. **Pick an example** and press *Run example* (recommended first), **or** drop the four NIfTI
   files of one patient into the upload box and press *Segment my files*. Files are recognised by
   their names (`-t1n`, `-t1c`, `-t2w`, `-t2f`, as in BraTS-PEDs).
2. Browse the result: choose the **plane**, the **sequence** shown underneath, the **overlay**
   and its **opacity**, then move the slice slider.
3. *Error vs expert* (examples only) colours voxels the model got right (green), added (red) or
   missed (blue) compared with the expert annotation.
4. Rotate and zoom the **3-D view** with the mouse.
5. Download the predicted mask (NIfTI, BraTS labels 1-4) and the 3-D model.

Uploaded files are processed in memory for this session only and are not kept.
"""

THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="rose", neutral_hue="slate")

with gr.Blocks(title="Paediatric HGG segmentation (course prototype)") as demo:
    gr.HTML(NOTICE_HTML)
    gr.HTML(HERO)
    with gr.Tabs():
        with gr.Tab("Segment"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=300):
                    with gr.Group():
                        ex = gr.Dropdown(choices=example_choices(),
                                         value=(example_choices() or [None])[0],
                                         label="Example patient (internal test set)")
                        btn_ex = gr.Button("Run example", variant="primary")
                    gr.Markdown("**or** upload your own case")
                    files = gr.File(file_count="multiple", file_types=[".nii", ".gz"],
                                    type="filepath", label="Four NIfTI files (T1, T1c, T2, FLAIR)")
                    btn = gr.Button("Segment my files", variant="secondary")
                    status = gr.Markdown()
                    cards = gr.HTML()
                    vols = gr.Dataframe(headers=["Region", "Model, cm³"], interactive=False, wrap=True,
                                        label="Volumes")
                    downloads = gr.File(label="Downloads", file_count="multiple")
                with gr.Column(scale=7, min_width=360):
                    with gr.Row():
                        plane = gr.Radio(PLANES, value="Axial", label="Plane")
                        seq = gr.Radio([n for _, n in SEQUENCES], value="T2-FLAIR",
                                       label="Sequence")
                    with gr.Row():
                        overlay = gr.Radio(OVERLAYS, value="Segmentation", label="Overlay")
                        opacity = gr.Slider(0, 1, value=0.5, step=0.05, label="Opacity")
                    view = gr.Image(label="Slice viewer", show_label=False, height=560,
                                    interactive=False)
                    legend = gr.HTML()
                    idx = gr.Slider(0, 154, step=1, value=77, label="Slice", interactive=False)
                    model3d = gr.Model3D(label="3-D view of the predicted tumour (drag to rotate)",
                                         clear_color=(0.06, 0.07, 0.12, 1.0), height=420)
        with gr.Tab("How to use"):
            gr.Markdown(HOWTO)
        with gr.Tab("About the model & limitations"):
            gr.Markdown(ABOUT)
    gr.HTML(NOTICE_HTML.replace("id='notice'", "class='notice2' style='background:#7f1d1d;"
                                "color:#fff;padding:10px 16px;border-radius:10px;font-size:14px'"))
    state = gr.State()

    outs = [status, cards, vols, plane, seq, overlay, idx, view, legend, model3d, downloads, state]
    btn_ex.click(run_example, inputs=ex, outputs=outs)
    btn.click(run_upload, inputs=files, outputs=outs)
    plane.change(on_plane, inputs=[state, plane, seq, overlay, opacity], outputs=[idx, view])
    for comp in (seq, overlay):
        comp.change(on_view, inputs=[state, plane, idx, seq, overlay, opacity],
                    outputs=[view, legend])
    idx.release(on_view, inputs=[state, plane, idx, seq, overlay, opacity], outputs=[view, legend])
    opacity.release(on_view, inputs=[state, plane, idx, seq, overlay, opacity],
                    outputs=[view, legend])

if __name__ == "__main__":
    demo.queue(max_size=8).launch(theme=THEME, css=CSS, max_file_size="200mb",
                                  show_error=True)
