# The Mirror That Lies — Faces and Fakes

ML II · RK2 final project · variant 2 · **Makpyr Alua (IT2-2306)**

> **Thesis:** a generator amplifies the majority of its training set.

A media-literacy group wants to show how easily realistic faces can be generated and what the generator inherits from its data.
This repository trains a VAE, a DCGAN and a WGAN-GP on a 20 000-image UTKFace subset (64×64), measures whether the demographic
majority is amplified, and serves a **labelled** generator plus a real-vs-synthetic detector behind FastAPI and Gradio.

## Contents

```
notebooks/mirror_that_lies.ipynb   all five stages, runs top-to-bottom in Colab (T4)
app/                               FastAPI service (/health, /predict, /generate) + Gradio UI at /ui
models/                            TorchScript generator.pt, detector.pt, metadata.json (exported by the notebook)
tests/                             11 pytest tests (API contract, validation, watermark, determinism)
scripts/make_dummy_models.py       tiny stand-in models so CI can run without trained weights
.github/workflows/ci.yml           lint (ruff) → test (pytest) → build (docker) + container smoke test
Dockerfile                         CPU image, non-root user, HEALTHCHECK
MODEL_CARD.md                      one-page model card (numbers filled in by the notebook)
outputs/results.json               every number in the report, produced by the notebook
```

## Reproduce

1. Open `notebooks/mirror_that_lies.ipynb` in Google Colab → *Runtime → Change runtime type → T4 GPU* → *Run all*.
   `FAST=True` gives a ~25 min smoke run; `FAST=False` is the configuration used in the report (~1.5 h).
2. Seeds are fixed (`SEED=42`); results that depend on randomness are reported as mean ± std over 5 seeds.
3. The notebook writes `models/`, `MODEL_CARD.md`, `outputs/results.json` and the MLflow store (`mlflow.db`).

## Run the service

```bash
# local
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --port 8000          # API docs: http://localhost:8000/docs, demo: http://localhost:8000/ui

# docker
docker build -t mirror-that-lies:v1.0.0 .
docker run -p 8000:8000 mirror-that-lies:v1.0.0
```

```bash
curl localhost:8000/health
curl -X POST localhost:8000/generate -H 'Content-Type: application/json' -d '{"seed": 1, "n": 2}'
curl -X POST localhost:8000/predict  -H 'Content-Type: application/json' \
     -d "{\"image_base64\": \"$(base64 -w0 face.png)\"}"
```

Every image from `/generate` is labelled twice: a visible red "SYNTHETIC – AI GENERATED" banner and a machine-readable PNG
text chunk `ai_generated=true` (required for deepfake-style content by Kazakhstan's AI law No. 230-VIII and EU AI Act Art. 50).

## Tests and CI

```bash
pip install -r requirements-dev.txt
pytest -q          # uses models/ if present, otherwise builds dummy models
ruff check .
```

GitHub Actions runs **lint → test → build**. The build job builds the Docker image, starts it and checks `/health`.
What CI does **not** check: model quality, fairness metrics or drift — those live in the notebook and MLflow.

## Experiment tracking

MLflow (sqlite store) logs parameters, metrics and figures for the VAE, both GANs and the detector:
`mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Monitoring and drift

The notebook simulates five production streams and computes **PSI** (10 quantile bins) and the **KS test** on the detector
score, face brightness and the first embedding component:

| PSI | Action |
|---|---|
| < 0.10 | no action |
| 0.10 – 0.25 | investigate: check input pipeline (compression, camera), sample and label 200 images |
| > 0.25 or KS p < 0.01 on score | alert: run the labelled canary set; if detector recall drops > 10 points → rollback / retrain |

*Data drift* (inputs change, e.g. darker or recompressed photos) shows up in PSI/KS on inputs.
*Concept drift* (a new generator: the same-looking inputs now mean "fake") can be invisible to PSI; it is caught only by the
labelled canary set of fresh fakes from new generators, refreshed weekly.

## Rollback plan

1. Every release is an immutable image tag (`mirror-that-lies:vX.Y.Z`) and an MLflow run; `models/metadata.json` stores the version.
2. Keep the last two good tags deployed-ready. Promotion requires: CI green, detector accuracy and AUC not worse than the current
   version on the frozen test set, FPR gap across race not larger.
3. **Rollback trigger:** `/health` not `ok`, error rate > 2 %, PSI on score > 0.25 with a canary recall drop, or a fairness
   regression (FPR gap ↑ by > 0.05).
4. **Rollback action:** redeploy the previous tag
   (`docker stop api && docker run -d --name api -p 8000:8000 mirror-that-lies:<previous>`), or `git revert` the commit that changed
   `models/` and let CI rebuild. Generator rollback is independent of detector rollback because both are separate TorchScript files.
5. After rollback: open an incident note, keep the failing inputs for analysis, retrain with them included.

## Data and ethics

UTKFace is for non-commercial research only. No face in this repository is used to identify anyone. Race and gender labels are the
dataset's coarse annotations and are used only to audit bias. See `MODEL_CARD.md`.

## Use of AI tools

Code structure and draft text were prepared with the help of Claude (Anthropic). All experiments were run, checked and interpreted
by the author, who can explain and reproduce every result.
