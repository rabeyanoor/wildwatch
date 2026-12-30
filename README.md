# WildWatch

**How far can an AI's wildlife count be trusted at a camera it has never seen, and how few human checks make it honest?**

Camera traps produce more photos than people can review, so classifiers do the counting. But cameras move, and classifiers fail quietly at new locations. WildWatch trains a species classifier at 10 locations of Caltech Camera Traps (CCT-20), applies it at 10 others, and tests which confidence intervals keep their promise when a person checks only a small random sample.

57,864 real images, 20 cameras, 5 hypotheses [registered before the photos were used](PREREGISTRATION.md), and 1,000 simulated labelling campaigns per camera and budget, all on one laptop.

![Demo: camera 105](docs/demo.png)

## What it found

**1. Treating each photo as independent breaks the promise.** Cameras fire in bursts, so three frames of one coyote are nearly one observation. Coverage of nominal 95 % intervals at unseen cameras, 100 bursts checked, common species (at least 5 % of images):

| interval | coverage | worst camera |
|---|---|---|
| prediction-powered, photos independent | 0.752 | 0.670 |
| prediction-powered, clustered by burst | 0.935 | 0.922 |
| **clustered + guard** | **0.960** | **0.948** |

**2. Rare species break the clustered interval too.** For species under 5 % with 50 bursts checked, it covers 0.425. If no checked burst contains an error, it claims almost no uncertainty. The guard adds two pseudo-bursts, one missed animal and one false alarm, and coverage rises to 1.000. The price is width: 7.4 percentage points instead of 3.2. That is conservative, not free.

**3. The classifier is still worth using.** It is right on only 44 % of images at unseen cameras. Even so, it cuts squared error 1.64x (95 % interval 1.31 to 2.12) compared with the same labels alone. The gain is uneven: 3.5x at one camera, 1.38x at the median one.

**4. Correcting without labels made things worse.** EM prior-shift correction raised the mean count error from 6.6 to 7.9 percentage points.

**5. Two things did not go as planned.** Raw counts were 1.48x worse at unseen cameras, just short of the 1.5x predicted, so H1 is scored as not met. And subtracting each camera's mean feature, meant to help at new places, hurt: plain features reached 49 % accuracy there.

## Method in one paragraph

Frozen DINOv2 ViT-S/14 features, a softmax probe, then a difference (PPI++) estimator: mean prediction over all of a site's images plus the mean error on the labelled bursts, with the weight on predictions tuned from the same labels. Variance is computed between bursts with a finite-population correction.

**What is and is not new.** Prediction-powered inference ([Angelopoulos et al.](https://arxiv.org/abs/2301.09633)) and its cluster-robust form ([Broska & Howes, 2026](https://arxiv.org/abs/2610.09601)) are existing work. This project adds the test at unseen camera locations with real bursts, the measurement of the rare-species failure, and the guard.

## Run it

```bash
uv venv && uv pip install -e ".[dev]"
make data        # 6.5 GB, resumable
make features    # about 30 min on an M5
make study       # about 4 min
make verify test # headline numbers recomputed by separate code, then 16 tests
make demo && open demo/index.html
```

## Limits

- One region and 10 unseen cameras. Uncertainty across cameras is resampled, but it is still ten.
- The classifier is deliberately simple. A detector-and-crop pipeline would do better; whether the coverage results hold there is untested.
- Expert labels are taken as truth, and checked bursts must be a random sample.
- The guard's size (two pseudo-bursts) was fixed in advance, not optimised.
- Many frames labelled `empty` or `dog` show people. The demo blanks those pictures.

## Next

A stronger detector-based classifier, a second region such as Snapshot Serengeti, choosing which bursts to check instead of sampling at random, and a guard that is less conservative.

Data: [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps), Beery, Van Horn and Perona, *Recognition in Terra Incognita*, ECCV 2018. Code: MIT.
