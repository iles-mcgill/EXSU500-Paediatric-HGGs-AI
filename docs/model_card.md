# Model card: paediatric high-grade glioma segmentation (EXSU 500, Group 19)

Course prototype for research and teaching. **Not a medical device. Not for clinical use.**

Live demo: [Hugging Face Space](https://huggingface.co/spaces/ANSAR181818/exsu500-phgg-segmentation) (source in [`interface/`](../interface/)).

## Intended use

- **Purpose:** research and teaching (McGill EXSU 500 course project). Automated 3-D segmentation of paediatric high-grade glioma on pre-treatment multiparametric brain MRI: whole tumour (primary target) and tumour subregions (secondary).
- **Intended users:** researchers, students and instructors.
- **Out of scope:** clinical diagnosis, treatment decisions, radiotherapy or surgical planning, response assessment, or any use on real patients. Every output must be reviewed by a qualified expert.

## Models

| Model | Type | Inputs | Output |
| --- | --- | --- | --- |
| Baseline | T2-FLAIR intensity threshold | T2-FLAIR | Whole-tumour mask |
| Classical ML | Voxel-wise random forest | T1, T1c, T2, T2-FLAIR | Subregion labels |
| Deep learning | nnU-Net v2, 3D full resolution | T1, T1c, T2, T2-FLAIR | Subregion labels + voxel-wise probabilities |

Labels (BraTS-PEDs): 1 enhancing tumour (ET), 2 non-enhancing tumour (NET), 3 cystic component (CC), 4 peritumoural oedema (ED). Whole tumour (WT) = labels 1-4; tumour core (TC) = ET + NET + CC.

**Threshold baseline.** T2-FLAIR intensities z-scored within the head; one threshold tuned on the training set; largest connected component kept.

**Random forest.** scikit-learn, 50 trees, maximum depth 12, minimum 20 samples per leaf, random seed 42. Nine features per voxel: z-scored intensity of each sequence, its 5 × 5 × 5 neighbourhood mean, and distance from the edge of the head. Training voxels sampled from 60 randomly selected training patients (up to 2,000 voxels per tumour label and 10,000 background voxels per patient); small isolated predictions removed after inference.

**nnU-Net.** nnU-Net v2.8.1, `3d_fullres` configuration, `nnUNetTrainer_100epochs` (100 epochs instead of the default 1,000, to fit free GPU time). nnU-Net's own 5-fold cross-validation was replaced by our split (`splits_final.json`, fold 0: 179 training / 39 validation patients). Predictions use the final checkpoint (`checkpoint_final.pth`) with nnU-Net's default test-time mirroring. Trained on a Google Colab NVIDIA Tesla T4 GPU (PyTorch 2.14.1).

## Data

BraTS-PEDs, Version 1 (The Cancer Imaging Archive, 2025; CC BY 4.0; doi:10.7937/DX5C-TJ86). See [DATA_LICENSE.md](../DATA_LICENSE.md).

- Labelled cohort: the 257 patients of the official training cohort (the only patients released with expert masks), from three sources: CBTN (116), DFCI (61) and the International DIPG/DMG Registry (80).
- One pre-treatment examination per patient; four co-registered sequences, 1 mm isotropic, 240 × 240 × 155, defaced (not skull-stripped).
- Patient-level split stratified by source, seed 42: 179 training / 39 validation / 39 test ([`splits/`](../splits/)). The test set was used once, after the models were fixed.
- Subregion prevalence in the test set: NET 39/39, ET 27/39, CC 14/39, ED 9/39.

## Evaluation (internal test set, n = 39)

Metrics per patient: Dice similarity coefficient and 95th-percentile Hausdorff distance (HD95). Empty-mask rule: both masks empty → Dice 1, HD95 0; exactly one empty → Dice 0, HD95 373.13 mm (diagonal of the 240 × 240 × 155 mm volume). 95% bootstrap confidence intervals over patients (1,000 resamples).

**Whole tumour**

| Model | Mean Dice [95% CI] | Median Dice [95% CI] | Mean HD95, mm [95% CI] |
| --- | --- | --- | --- |
| nnU-Net | 0.863 [0.776-0.924] | 0.933 [0.919-0.955] | 14.4 [2.7-37.6] |
| Random forest | 0.459 [0.357-0.553] | 0.446 [0.319-0.586] | 46.4 [37.6-55.1] |
| T2-FLAIR threshold | 0.256 [0.152-0.361] | 0.000 [0.000-0.183] | 56.7 [45.1-67.0] |

Paired differences in WT Dice: nnU-Net − random forest 0.404 [0.318-0.503], Wilcoxon p = 1.1 × 10⁻⁷; random forest − threshold 0.203 [0.075-0.336], p = 0.011.

**Subregions (mean Dice [95% CI], averaged over all 39 test patients)**

| Region (patients with region) | nnU-Net | Random forest |
| --- | --- | --- |
| TC (39) | 0.832 [0.745-0.904] | 0.425 [0.327-0.513] |
| NET (39) | 0.729 [0.630-0.823] | 0.374 [0.279-0.456] |
| ET (27) | 0.481 [0.362-0.606] | 0.128 [0.076-0.187] |
| CC (14) | 0.462 [0.317-0.604] | 0.138 [0.051-0.241] |
| ED (9) | 0.619 [0.478-0.760] | 0.076 [0.014-0.157] |

Patients without a subregion are scored by the empty-mask rule (Dice 1 if the model predicts nothing, 0 otherwise), which strongly affects ET, CC and ED. For example, among the 9 patients who actually have oedema, mean ED Dice is 0.35 for nnU-Net and 0.11 for the random forest.

**Failure cases.** nnU-Net had WT Dice 0 in 2 of 39 test patients: one very small tumour (0.85 cm³) that was missed entirely, and one tumour (52.6 cm³) segmented in the wrong place.

**Inference time** (per patient, excluding data loading): threshold 0.83 ± 0.12 s and random forest 23.1 ± 1.8 s on a 2-core Colab CPU (10 validation patients); nnU-Net 12.9 ± 0.6 s on a Tesla T4 GPU (39 test patients).

**Confidence and interpretability.** nnU-Net returns voxel-wise softmax probabilities; the interface shows the tumour-probability map (1 − probability of background) and an error map against the expert mask for example cases. Probabilities are not calibrated.

## Limitations and populations not covered

- Single public dataset, mostly from U.S. institutions, enriched for DIPG/DMG; internal test only, no external validation.
- Small test set (39 patients); rare subregions (CC, ED) are present in few patients, so their estimates are uncertain.
- Pre-treatment baseline scans only; not validated on post-operative or follow-up imaging, adult gliomas, low-grade or other paediatric tumours, or scanners and protocols outside the source institutions.
- Inputs must be preprocessed like BraTS-PEDs (co-registered, 1 mm grid); other preprocessing may degrade results without warning.
- The model can fail completely on individual patients (2/39), including very small tumours.
- Expert reference segmentations carry inter-observer variability.
- Results are from one training run of each model (random forest seed 42; nnU-Net fold 0).

## Ethical considerations

Data are de-identified and defaced by TCIA. No MRI data or model weights are stored in this repository; the public demo bundles three de-identified internal test cases from BraTS-PEDs (CC BY 4.0) with attribution. The demo displays a permanent notice that it is not a medical device.
