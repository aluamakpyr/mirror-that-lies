# Model Card — The Mirror That Lies (WGAN-GP face generator + real/synthetic detector)

**Owner:** Makpyr Alua (IT2-2306) · **Version:** v1.0.0 · **Date:** 2026-12-12 · **Course:** ML II, RK2 (variant 2)

## Intended use
Media-literacy demonstration: show how easily realistic faces are generated and what the generator inherits from its data.
Every generated image is visibly labelled "SYNTHETIC" and carries a machine-readable PNG tag (`ai_generated=true`).
**Out of scope:** identity verification, forensic or legal decisions, moderation without human review, any use on real people's photos to accuse them of being fake.

## Models
* Generator: WGAN-GP, DCGAN architecture, z=128, 64×64 RGB, 6 epochs.
* Detector: 4-block CNN (~0.4M params), trained on 3000 real + 3000 WGAN-GP faces, threshold 0.5.

## Data
UTKFace (aligned & cropped), random subset of 8000 faces, 85/15 stratified split. Non-commercial research licence.
Composition (train): White 43%, Black 19%, Asian 15%, Indian 16%, Others 7%; female 48%.
Race/gender labels are the dataset's own annotations (5 coarse categories, binary gender) — a simplification that erases many identities.

## Performance (mean ± std over 3 seeds)
* Generator FID 301.882 ± 0.366 (real-vs-real floor 15.584); precision 0.000, recall 0.000.
* Detector accuracy 1.000 ± 0.000, AUC 1.000; recall on unseen DCGAN 0.000, unseen VAE 0.000.

## Fairness findings
* Majority amplification (White share, generated / real): AR = 1.978 [95% CI 1.915, 2.039]; TVD = 0.443; min representation ratio = 0.000.
* Detector equalized-odds gap across race: 0.000.
* Proxy: face brightness alone predicts non-White with AUC 0.597; removing the race label does not remove race.

## Mitigations
Importance resampling of generator outputs (λ trade-off curve) and per-group detector thresholds (accuracy vs FPR-gap curve); see report Stage 3.

## Limitations and risks
Attributes of generated faces are estimated by an auditor classifier (accuracy race 0.793), so proportions carry its error; 64×64 resolution; one training seed per generator; detector does not generalise to unseen generators and degrades under JPEG compression and darker images (see drift tests). Misuse: generated faces could be used for fake profiles — mitigated by visible + machine-readable labels.

## Would I sign it?
Yes for the classroom media-literacy demo with the labels and disclaimers above; **no** for any decision about a real person.
