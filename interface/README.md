---
title: Paediatric HGG Segmentation (EXSU 500 prototype)
emoji: 🧠
colorFrom: gray
colorTo: red
sdk: gradio
sdk_version: "6.32.0"
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Course prototype, not a medical device
---

# Paediatric high-grade glioma segmentation (course prototype)

**Course prototype for research and educational purposes only. Not a medical device. Not for clinical use.**

EXSU 500 (AI in Medicine, McGill University), Group 19: I. Aguilar-Valdez, S. Gill, I. Ousmer, A. Tlemussov.

The app runs the team's trained nnU-Net v2 (3D full resolution, 100 epochs, fold 0 of our
patient-level split) on four co-registered MRI sequences (T1, T1 contrast-enhanced, T2,
T2-FLAIR) and returns:

- the segmentation with BraTS-PEDs labels (1 enhancing tumour, 2 non-enhancing tumour, 3 cystic component, 4 peritumoural oedema);
- predicted volumes of each region;
- a voxel-wise tumour-probability map (1 − softmax probability of background) and an uncertainty summary;
- an interactive slice viewer (plane, sequence, overlay, opacity) and, for the bundled example cases,
  an error map against the expert annotation (correct / false positive / missed);
- an interactive 3-D model of the predicted subregions;
- the predicted mask (NIfTI) and the 3-D model (.glb) for download.

Inputs must be preprocessed like BraTS-PEDs (same 3-D grid for all four sequences, 1 mm isotropic).
Runs on Hugging Face ZeroGPU (GPU attached per request, test-time mirroring on, as in the reported
results) or on CPU basic (mirroring off by default to keep run time acceptable; `USE_MIRRORING=1` to switch on).

Training data: BraTS-PEDs, The Cancer Imaging Archive, CC BY 4.0, doi:10.7937/DX5C-TJ86.
Code, model card and evaluation: https://github.com/iles-mcgill/EXSU500-Paediatric-HGGs-AI

## Files

```
app.py
requirements.txt
model/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/
    dataset.json
    plans.json
    fold_0/checkpoint_final.pth
examples/BraTS-PED-xxxxx-000/        (internal test cases, optional; one folder per case)
    BraTS-PED-xxxxx-000-t1n.nii.gz, -t1c, -t2w, -t2f, -seg
```
