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
