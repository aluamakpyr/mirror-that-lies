# The Mirror That Lies — Faces and Fakes

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aluamakpyr/mirror-that-lies/blob/main/notebooks/mirror_that_lies.ipynb)
![CI](https://github.com/aluamakpyr/mirror-that-lies/actions/workflows/ci.yml/badge.svg)

**Machine Learning II · RK2 Final Project · Variant 2**
**Author:** Makpyr Alua · IT2-2306 · Student ID 37566

> **Thesis:** a generator amplifies the majority of its training set.

## 1. What this project is about

A media-literacy group wants to show students two things: how easy it is to generate realistic human faces,
and what a face generator *inherits* from the photos it was trained on. This project:

1. explores a face dataset without labels (clustering, PCA / t-SNE / UMAP);
2. trains three generators — **VAE**, **DCGAN** and **WGAN-GP** — and compares quality, stability and mode collapse;
3. measures whether the generated faces over-represent the majority group (age, gender, race) with 95% bootstrap
   intervals, checks a proxy feature (skin brightness), and tests two mitigations;
4. deploys a **labelled** generator and a real-vs-synthetic detector behind FastAPI + Gradio in Docker, with tests,
   CI, MLflow tracking, drift monitoring and a rollback plan;
5. connects the results to the *Gender Shades* audit and to regulation (Kazakhstan AI law No. 230-VIII, EU AI Act Art. 50).

## 2. Data

| | |
|---|---|
| Dataset | [UTKFace](https://susanqq.github.io/UTKFace/) (Zhang et al., CVPR 2017), mirror [`nu-delta/utkface`](https://huggingface.co/datasets/nu-delta/utkface); fallback Kaggle `jangedoo/utkface-new` |
| Size used | 15 000 random faces (assignment limit: 20 000), resized to 64×64 RGB |
| Labels | age 0–116, gender (0 male, 1 female), race (0 White, 1 Black, 2 Asian, 3 Indian, 4 Others) — parsed from file names |
| Split | 85 % train / 15 % test, stratified by race × gender |
| Licence | non-commercial research only |

The sample is random, not balanced, on purpose: amplification of the majority can only be tested on the natural imbalance.
Labels are used only to audit bias, never to predict anyone's race.

## 3. Pipeline

| Stage | What is done | Main methods |
|---|---|---|
| 0 | Load UTKFace, EDA (age, gender, race, race × gender, mean faces, brightness) | pandas, matplotlib |
| 1 · Unsupervised (25) | ResNet-50 embeddings → PCA-50; PCA vs t-SNE vs UMAP (trustworthiness, distance correlation); K-Means, Agglomerative (Ward), GMM; k chosen by 5 criteria; 20-bootstrap ARI stability; cluster profiles in plain language; **trap:** Gaussian null model | scikit-learn, umap-learn |
| 2 · Generative (25) | VAE with β-sweep, DCGAN, WGAN-GP; latent space + interpolation; FID / KID over 5 seeds; precision / recall / density / coverage; 3 mode-collapse tests; TSTR; nearest-neighbour privacy check; real-vs-fake detector | PyTorch, torchmetrics |
| 3 · Ethics & bias (20) | attribute shares real vs generated (95 % bootstrap CI); amplification ratio, TVD, min-representation ratio; detector FPR / FNR by group; race × gender; brightness proxy; mitigation 1 (importance resampling) and 2 (per-group thresholds) with trade-off curves; Model Card | numpy, scipy |
| 4 · MLOps (20) | TorchScript export; FastAPI `/health` `/predict` `/generate` + Pydantic; Gradio UI; Dockerfile; 11 pytest; GitHub Actions; MLflow; drift (PSI + KS) in 5 scenarios; rollback | FastAPI, Docker, MLflow |
| 5 · Reflection (10) | Gender Shades case study; essay "My project in 2030" | — |

## 4. How to run the notebook in Google Colab

1. Click the **Open in Colab** badge above (for a private repo: in Colab choose *File → Open notebook → GitHub*,
   tick *Include private repos* and authorise GitHub).
2. *Runtime → Change runtime type → **T4 GPU*** → Save.
3. In the **CONFIG** cell:
   * `FAST = True` — smoke test, ~15 min (check that everything runs);
   * `FAST = False` — run used in the report, ~40 min;
   * `USE_DRIVE = True` — keeps data and checkpoints on Google Drive, so a disconnected session continues from saved models.
4. *Runtime → Run all*. The first cell installs packages (~2 min), the data cell downloads UTKFace (~3 min).
5. The last cell downloads `mirror_that_lies_repo.zip` with trained models, `MODEL_CARD.md`, `outputs/results.json`
   and all figures. Copy `models/`, `outputs/` and `MODEL_CARD.md` into this repository and commit them.

Every number in the report is saved to `outputs/results.json`; seeds are fixed (`SEED = 42`), and results that depend on
randomness are reported as mean ± std over 5 seeds.

## 5. Repository structure

```
notebooks/mirror_that_lies.ipynb   all five stages, top to bottom
app/
  main.py                          FastAPI: /health, /predict, /generate, Gradio mounted at /ui
  model.py                         TorchScript loading, preprocessing (same as in training), watermark + PNG tag
  schemas.py                       Pydantic request/response models
  ui.py                            Gradio demo (Generate / Detect tabs)
models/                            generator.pt, detector.pt, metadata.json (exported by the notebook)
tests/                             11 pytest tests: API contract, validation, watermark, determinism
scripts/make_dummy_models.py       tiny stand-in models so CI runs without trained weights
.github/workflows/ci.yml           lint (ruff) → test (pytest) → build (docker) + /health smoke test
Dockerfile                         CPU image, non-root user, HEALTHCHECK
MODEL_CARD.md                      one-page model card (generated by the notebook)
outputs/results.json, figures/     all numbers and figures (generated by the notebook)
```

## 6. Run the service

```bash
# local
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --port 8000        # API docs: http://localhost:8000/docs · demo: http://localhost:8000/ui

# docker
docker build -t mirror-that-lies:v1.0.0 .
docker run -p 8000:8000 mirror-that-lies:v1.0.0
```

```bash
curl localhost:8000/health
curl -X POST localhost:8000/generate -H 'Content-Type: application/json' -d '{"seed": 1, "n": 2}'
curl -X POST localhost:8000/predict  -H 'Content-Type: application/json' \
     -d "{\"image_base64\": \"$(base64 -i face.png)\"}"
```

Every image from `/generate` is labelled twice: a visible red **"SYNTHETIC – AI GENERATED"** banner and a
machine-readable PNG text chunk `ai_generated=true`.

## 7. Tests and CI

```bash
pip install -r requirements-dev.txt
pytest -q          # uses models/ if present, otherwise builds dummy models
ruff check .
```

GitHub Actions runs **lint → test → build** on every push. The build job builds the Docker image, starts the container
and checks `/health`. CI checks the code and the API contract; it does **not** check model quality, fairness or drift —
those are measured in the notebook and logged to MLflow.

## 8. Experiment tracking

MLflow (sqlite store) logs parameters, metrics and figures for the VAE, both GANs, the detector and the drift simulation:
`mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## 9. Monitoring and drift

The notebook simulates five production streams — no change, darker photos, JPEG re-upload, a new generator (VAE),
a demographic shift — and computes **PSI** (10 quantile bins) and the **KS test** on the detector score, face brightness
and the first embedding component.

| PSI | Action |
|---|---|
| < 0.10 | no action |
| 0.10 – 0.25 | investigate the input pipeline (compression, camera); label a sample of 200 images |
| > 0.25 or KS p < 0.01 on the score | alert: run the labelled canary set; if detector recall drops > 10 points → rollback or retrain |

*Data drift* (inputs change) shows up in PSI/KS. *Concept drift* (a new generator) can be invisible to PSI and is caught
only by a labelled canary set of fresh fakes.

## 10. Rollback plan

1. Every release is an immutable image tag (`mirror-that-lies:vX.Y.Z`) and an MLflow run; `models/metadata.json` stores the version.
2. Promotion requires: CI green; detector accuracy and AUC not worse on the frozen test set; FPR gap across race not larger.
3. **Triggers:** `/health` not `ok`; error rate > 2 %; PSI on score > 0.25 with a canary recall drop; FPR gap up by > 0.05.
4. **Action:** redeploy the previous tag (`docker run -d -p 8000:8000 mirror-that-lies:<previous>`) or `git revert` the commit
   that changed `models/` and let CI rebuild. Generator and detector roll back independently.
5. After rollback: write an incident note, keep the failing inputs, retrain with them.

## 11. Ethics

UTKFace is used for non-commercial research only. Race and gender labels are coarse (5 categories, binary gender) and are
used only to audit bias. The detector gives a probability, not a verdict, and must not be used to decide whether a real
person's photo is fake. See `MODEL_CARD.md`.

## 12. References

Kingma & Welling 2013 (VAE) · Higgins et al. 2017 (β-VAE) · Radford et al. 2015 (DCGAN) · Gulrajani et al. 2017 (WGAN-GP) ·
Heusel et al. 2017 (FID) · Bińkowski et al. 2018 (KID) · Kynkäänniemi et al. 2019, Naeem et al. 2020 (precision/recall, density/coverage) ·
Arora & Zhang 2017 (birthday test) · McInnes et al. 2018 (UMAP) · van der Maaten & Hinton 2008 (t-SNE) · Lipton et al. 2018 (BBSE) ·
Choi et al. 2020 (fair generative modeling) · Buolamwini & Gebru 2018 (Gender Shades) · Mitchell et al. 2019 (Model Cards).
Full links are in the first cells of the notebook.

## 13. Use of AI tools

Code structure and draft text were prepared with the help of Claude (Anthropic). All experiments were run, checked and
interpreted by the author, who can explain and reproduce every result.
