# WildWatch

**Drop in camera-trap photos and see which animals came by.** WildWatch finds each animal, names it, counts it, and asks you when it is not sure. It runs entirely in your browser, so photos never leave your device.

### [Open the app](https://rabeyanoor.github.io/wildwatch/) · [Read the research](https://rabeyanoor.github.io/wildwatch/study/)

![The WildWatch app sorting example photos](docs/app.png)

## Why

Conservation teams collect millions of camera-trap photos, far more than people can look through. AI can sort them, but it makes quiet mistakes when a camera is put somewhere new. WildWatch does the sorting, shows its doubts, and measures how far its counts can be trusted.

## How it works

1. **Find.** MegaDetector draws a box around each animal, person or vehicle.
2. **Name.** DINOv2, fine-tuned here on 13,674 animal crops, names what is in the box.
3. **Ask.** Doubtful photos turn orange. You confirm or correct them and the count updates.

People it finds are blurred on screen. The page is available in English and Bangla.

## How good it is

Measured on 25,000 photos from ten camera locations the model never saw in training ([CCT-20](https://lila.science/datasets/caltech-camera-traps)):

| | Unseen cameras | Cameras seen in training |
|---|---|---|
| Photos named correctly | **73 %** | 84 % |
| Correct when the app says it is sure | **90 %** | 97 % |
| Photos settled without a person | 67 % | 77 % |

The first version of the classifier, which looked at whole photos, reached 44 % at the average unseen camera. Finding the animal first made the difference.

**Limits.** It knows 14 kinds of animals from the American Southwest and will give any other animal a wrong name. It is weak on rodents and often misses very small or dark animals. "Sure" was set for 95 % on training cameras and delivers 90 % at new ones.

## The research question

If a person checks only a small random sample of photos, how honest is the error bar on the corrected count? Two rounds, with hypotheses [written down in advance](PREREGISTRATION.md), and 1,000 simulated checking sessions per camera and sample size.

| Nominal 95 % intervals, unseen cameras | Common species, 100 bursts checked | Rare species (under 5 %), 50 bursts checked |
|---|---|---|
| Every photo treated as independent | 79 % | 37 % |
| Clustered by burst | 93 % | 41 % |
| **Clustered, with the guard** | **98 %** | **100 %** |

- Cameras fire in bursts, so photos are not independent, and ignoring that makes error bars far too narrow.
- The standard fix still fails for rare species: if no checked burst holds a mistake, it reports almost no uncertainty.
- A small guard, two imagined mistakes added to the sample, restores coverage. The price is wider intervals (7.1 points instead of 2.3 for rare species).
- A much better classifier did not repair the error bars. Both rounds show the same failure.
- One of the nine predictions missed: in round one, raw counts were 1.48 times worse at unseen cameras, not the predicted 1.5.

Prediction-powered inference ([Angelopoulos et al.](https://arxiv.org/abs/2301.09633)) and its cluster-robust form ([Broska & Howes](https://arxiv.org/abs/2610.09601)) are existing work. New here are the test at unseen camera locations with real bursts, the measured rare-species failure, and the guard.

## Run it yourself

```bash
python -m http.server -d app        # the app, at http://localhost:8000
```

To rebuild everything (Apple silicon or a GPU, 8 GB of disk, about 2.5 hours after the download):

```bash
uv venv && uv pip install -e ".[dev]"
make data features study            # round one
make detect species round2 web      # round two and the browser models
make verify test
```

| Path | What is there |
|---|---|
| `app/` | the website: page, browser inference, models, research page |
| `src/wildwatch/` | detection, fine-tuning, estimators, both studies |
| `tests/` | 29 tests, including browser code checked against Python |
| `results/` | every table behind the numbers above |

## Credits and licence

Photos: Caltech Camera Traps, Beery, Van Horn and Perona, *Recognition in Terra Incognita*, ECCV 2018. Detector: [MegaDetector v1000 "sorrel"](https://github.com/agentmorris/MegaDetector), whose YOLO11 weights (`app/models/detector.onnx`) are under AGPL-3.0. Backbone: DINOv2, Apache-2.0. Code in this repository: MIT.
