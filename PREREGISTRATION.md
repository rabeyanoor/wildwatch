# Preregistration

Written 2026-12-30, before any image of the dataset was opened. Only the
annotation files had been read (locations, bursts, species counts), and the
estimators had been checked on synthetic sites with known truth. Deviations are
recorded at the bottom.

## Question

A camera is placed somewhere new. A classifier trained at other locations scores
every image, and a person has time to review a few bursts. What can be said about
the share of images showing each species, and is the stated uncertainty honest?

## Prior work this does not claim

Prediction-powered inference (Angelopoulos et al., 2301.09633), its cluster-robust
form (Broska & Howes, 2610.09601), and the finding that ecological metrics can be
sensitive to classifier error (2408.14348). The contribution is the test at unseen
camera locations with real bursts, the rare-species failure, and the guard.

## Design

- **Data.** CCT-20: 57,864 images, 10 seen and 10 unseen locations.
- **Model.** Frozen DINOv2 ViT-S/14 features, softmax probe trained on `train`
  plus half of the `cis_val` bursts (`train` has no empty images); the other half
  selects weight decay. No unseen location informs any choice.
- **Primary variant.** Site-centred features. Plain features are an ablation.
- **Predictions.** Estimators receive softmax probabilities. The "raw count" of H1
  is what practitioners report: the share of images whose top class is the species.
- **Seeds.** Probe seed 0 is primary; seeds 1 and 2 repeat H1 and H4.
- **Target.** Finite-population share of a site's images showing each of 15 classes.
- **Labels.** Simple random sample of 25, 50, 100 or 200 sequences; 1,000 replicates.
- **Intervals.** Nominal 95 %. Uncertainty over sites by resampling sites.
- **Strata.** common (true share >= 5 %), rare (0-5 %), absent.

## Hypotheses

**H1. Raw counts mislead at new places.** Mean absolute error of the uncorrected
share, over species present, is at least 1.5x larger at unseen than at seen sites.

**H2. Independence is a false promise.** `ppi_iid` coverage for common species at
100 sequences is below 0.90 at unseen sites, while `ppi_cluster` is at least 0.92.

**H3. Rare species break the cluster-robust interval too.** `ppi_cluster` coverage
for rare species is below 0.85 at 50 sequences; `ppi_guarded` is at least 0.93.

**H4. Predictions save labels even at unseen sites.** For common species at 100
sequences, squared-error ratio labels-only / PPI is at least 1.3 on average.

**H5. Label-free repair is not enough.** EM prior correction does not bring the
unseen-site error of H1 below the RMSE of 50 labelled sequences without a model.

Location 0 has one image per sequence, so it is a natural control: `iid` and
`cluster` should agree there.

## Deviations

1. **Info strip (before any feature was computed).** One frame per camera was opened
   to check the crop of the burned-in date strip. The code cropped the bottom of every
   frame; 18 of 20 cameras print the strip on top. The crop now follows the frame
   format. No label or prediction was involved.
2. **Half precision.** Features were computed in float16 on the GPU after a check on
   256 images (minimum cosine similarity with float32: 0.99998).

## Outcome (2026-12-30)

| | Threshold | Observed | Verdict |
|---|---|---|---|
| H1 | ratio >= 1.5 | 1.48 (site bootstrap 1.03 to 2.20); seeds 1, 2: 1.60, 1.60; plain features: 1.94 | **not met** |
| H2 | iid < 0.90, cluster >= 0.92 | 0.752, 0.935 | met |
| H3 | cluster < 0.85, guarded >= 0.93 | 0.425, 1.000 | met |
| H4 | ratio >= 1.3 | 1.64 (1.31 to 2.12); seeds 1.58, 1.58; plain 2.20; median site 1.38 | met |
| H5 | EM error not below labels-only RMSE at 50 | 0.0794 against 0.0358 | met |

Site-centring, chosen in advance as primary, did worse than plain features at unseen
sites (accuracy 0.439 against 0.492). It stays primary because that was the plan.

## Second round: a detector-based classifier (registered before it was scored)

The first classifier looked at whole frames and was right on 44 % of images at unseen
cameras. The second finds animals with MegaDetector (v1000 "sorrel"), crops them, and
names them with DINOv2 whose top four blocks are fine-tuned on training-camera crops.
Same split, same label samples, same estimators. Epoch and confidence threshold are
chosen on seen-camera validation images only.

- **R1.** Accuracy at unseen cameras is at least 0.60.
- **R2.** The interval findings do not depend on the classifier: `ppi_iid` stays below
  0.90 for common species at 100 bursts, `ppi_cluster` stays below 0.85 for rare species
  at 50, and `ppi_guarded` is at least 0.93 in both.
- **R3.** The better classifier saves more labels: the H4 ratio exceeds 1.64.
- **R4.** The app's "sure" label, set for 95 % accuracy on seen-camera validation images,
  falls below 95 % at unseen cameras.

### Deviation in round two

As first coded, an image with no detected box scored 1.0 for "empty". On the seen-camera
validation images no threshold then reached 95 % accuracy. "Empty" is now never called
sure, and the threshold is chosen among images where something was named. This was
changed after the first scoring run had been seen; R1 to R3 do not depend on it.

### Outcome of round two (2026-12-30)

| | Threshold | Observed | Verdict |
|---|---|---|---|
| R1 | accuracy >= 0.60 | 0.729, mean of ten unseen cameras (0.674 to 0.796) | met |
| R2 | iid < 0.90 common@100; cluster < 0.85 rare@50; guarded >= 0.93 in both | 0.789; 0.411; 0.977 and 1.000 | met |
| R3 | H4 ratio > 1.64 | 4.16 (2.75 to 6.04), median camera 2.84 | met |
| R4 | "sure" accuracy < 0.95 at unseen cameras | 0.903 on the 67 % called sure | met |
