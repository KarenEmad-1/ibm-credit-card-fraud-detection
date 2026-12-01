# Credit Card Fraud Detection: IBM Synthetic Transactions

[![CI](https://github.com/KarenEmad-1/ibm-credit-card-fraud-detection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KarenEmad-1/ibm-credit-card-fraud-detection/actions/workflows/ci.yml)

Fraud detection on **24.4 million** synthetic credit card transactions (IBM, 2,000 users, 1991–2020), where only 0.12% are fraud. Models are trained on years up to 2017, tuned on 2018, and the 2019 test year is scored once, with leakage tested in pytest. On that test year, CatBoost reaches a **PR-AUC of 0.48 without geography features, about 400× the 0.0012 base rate** (statistically tied with Random Forest). The key finding is a **geography shortcut** in the data: transactions in foreign merchant states are 50–100% fraud versus about 0.03% at domestic ones, which looks like an artefact of the generator. With merchant geography, the same model scores 0.87, so the lower, more honest number is the headline.

> **Live demo (static):** https://karenemad-1.github.io/ibm-credit-card-fraud-detection/
>
> A static GitHub Pages copy of the dashboard, using January samples of 2019 (test) and 2018 (validation). It runs in your browser: no server and no hosted API. See [CI and deployment](#ci-and-deployment).

![FRAUD-OPS SHORTCUT screen: CatBoost test PR-AUC falls from 0.873 to 0.481 when geography is removed](reports/figures/dashboard_shortcut.png)

**Tech stack:** Python · pandas · scikit-learn · CatBoost · PyTorch · Optuna · SHAP · pytest · FastAPI · Preact + D3 · Docker · GitHub Actions

> **Status:** complete. All four models were scored once on the 2019 test year (see [Results](#results-2019-test-year)). A feed-forward network was added afterwards and is reported on validation only (see [MLP](#add-on-feed-forward-network-validation-only)), as is a two-stage cascade (see [Cascade](#add-on-two-stage-cascade-validation-only)).

## Key findings

| Finding | What it means for modeling |
|---|---|
| Fraud is **0.122%** of transactions (1 in 818) | Accuracy is useless. Evaluate with PR-AUC and recall at a fixed precision |
| Online is **11% of volume but ~62% of fraud** | Payment channel is a strong feature |
| Foreign merchant states show **50–100% fraud** vs ~0.03% domestic | Probably a synthetic-data shortcut. Measured with an ablation, not trusted blindly |
| **2020 has 0 frauds** in 336k transactions (~400 expected) | Labels look missing, so 2020 is excluded from evaluation |
| A first purchase at a new merchant is **12.8× more likely** to be fraud | Per-card history features carry real signal |
| Missing merchant state/zip is structural (online transactions) | Encoded explicitly, not imputed |
| Four selection methods agree on dropping 6 of 36 features, with no loss in validation PR-AUC | Every model uses the same 30 selected features |
| Tuned CatBoost has a validation PR-AUC of 0.900 with `merchant_state`, 0.864 without it and 0.480 with the direct geography features removed | The geographic shortcut is large, so results are reported with and without it |
| User snapshot features (age, income, FICO…) add nothing | Excluded: leakage risk with no benefit |
| A plain feed-forward network (MLP) scores 0.455 validation PR-AUC with geography and **0.161 without it**, vs the FT-Transformer's 0.424 without it | The FT-Transformer's architecture is what makes it competitive, not just being a neural network. The MLP is scored on validation only ([details](#add-on-feed-forward-network-validation-only)) |
| A cheap gate in front of CatBoost ("System 1" before "System 2") sent only **0.7%** of traffic to CatBoost using `is_international` alone, but kept just **88.5%** of its catches once online and domestic fraud appeared in November 2018. Without geography, only logistic regression kept 95%, at 12% of traffic and about 3.8× less compute | A fast screen is only as good as the fraud pattern it was written for: it needs drift monitoring like any model. Validation only ([details](#add-on-two-stage-cascade-validation-only)) |

## Approach

- **Chronological split:** train 1991–2017 · validation 2018 (2,491 frauds) · test 2019 (2,087 frauds). A random split would let the model learn from the future.
- **Per-card history features** use only *past* transactions: activity in the last 1h/24h, recent errors, time since the last transaction, new-merchant flag, and amount vs the card's own history.
- **Leakage is tested, not assumed:** the history features are identical whether or not future data is present (truncation test), windowed counts match a brute-force recount, and encoders are fitted on the training period only. These checks run as tests: `pytest tests/`.
- **No label-derived features.** In production, fraud labels arrive weeks late.

## Roadmap

1. ~~EDA~~ ([`01_eda.ipynb`](notebooks/01_eda.ipynb))
2. ~~Checked table joins, chronological split and feature engineering~~ ([`02_features_split.ipynb`](notebooks/02_features_split.ipynb))
3. ~~Feature selection with four techniques: correlation + mutual information, L1 logistic regression, CatBoost importance, permutation importance~~ ([`03_feature_selection.ipynb`](notebooks/03_feature_selection.ipynb))
4. ~~Traditional models: logistic regression and Random Forest, tuned with Optuna~~ ([`04_traditional_models.ipynb`](notebooks/04_traditional_models.ipynb))
5. ~~CatBoost, then tuning~~ ([`05_catboost.ipynb`](notebooks/05_catboost.ipynb))
6. ~~FT-Transformer (deep learning for tabular data), then tuning~~ ([`06_ft_transformer.ipynb`](notebooks/06_ft_transformer.ipynb))
7. ~~Ablations: geographic shortcut, user-snapshot leakage, per-segment performance~~ ([`07_ablations.ipynb`](notebooks/07_ablations.ipynb))
8. ~~Final evaluation of all models on the 2019 test year (once), with bootstrap confidence intervals and SHAP~~ ([`08_final_evaluation.ipynb`](notebooks/08_final_evaluation.ipynb))
9. ~~Add-on: feed-forward network (MLP), validation only~~ ([`09_mlp.ipynb`](notebooks/09_mlp.ipynb))
10. ~~Add-on: two-stage cascade (fast gate, then CatBoost), validation only~~ ([`10_cascade.ipynb`](notebooks/10_cascade.ipynb))

Every model uses the same split, the same metrics (PR-AUC, recall at fixed precision) and a decision threshold chosen on validation. The original reasoning behind the phases is in section 8 of the EDA notebook.

## Results: 2019 test year

The test year (1.72M transactions, 2,087 frauds) was scored **once**, after every model, feature set and threshold was frozen on validation. **B** is the headline variant: geography removed (`is_international`, `zip_freq`). **A** keeps it.

| Model | Val PR-AUC (B) | **Test PR-AUC (B)** | 95% bootstrap CI | Test PR-AUC (A) |
|---|---|---|---|---|
| CatBoost | 0.480 | **0.481** | 0.454–0.504 | 0.873 |
| Random Forest | 0.483 | **0.463** | 0.443–0.485 | 0.737 |
| FT-Transformer | 0.424 | **0.417** | 0.392–0.441 | 0.478 |
| Logistic regression | 0.020 | **0.011** | 0.010–0.013 | 0.132 |
| MLP (add-on)* | 0.161 | — | — | — |

\* The MLP was added after the test year was scored, so it has no test score by design. It is scored on 2018 validation only (B 0.161, A 0.455); see [Add-on: feed-forward network](#add-on-feed-forward-network-validation-only).

- **Validation scores held on test.** Every B model is within 0.02 of its validation score, so model selection did not overfit validation.
- **CatBoost and Random Forest are statistically tied** on B: CatBoost leads by 0.018, with a paired bootstrap CI of −0.012 to +0.044. Both beat FT-Transformer significantly. Gradient-boosted and bagged trees beat the deep tabular model here.
- **Logistic regression B (0.011) is weak but not broken.** The fraud base rate is 0.0012, so a random ranking scores about 0.001 and LR B is roughly 9× chance. With geography removed, the remaining signal lives in interactions (channel × new merchant × amount vs the card's history), which a linear model can't represent without hand-built cross terms. That is why the tree models gain so much over it.
- **The geographic shortcut is worth 0.39 PR-AUC** (CatBoost A − B, CI 0.378–0.410), which confirms the ablation finding on unseen data.

Figures: [`test_pr_curves.png`](reports/figures/test_pr_curves.png), [`shap_share_heatmap.png`](reports/figures/shap_share_heatmap.png), [`shap_beeswarms.png`](reports/figures/shap_beeswarms.png). Tables: `reports/test_*.csv`, `reports/shap_importance_share.csv`.

### Limitations

- **One fraud pattern in test.** All 2,087 test frauds are in-store international transactions, none domestic or online (in validation, 94% were). The models are therefore tested on one fraud pattern. Within that segment, CatBoost B reaches 0.877 PR-AUC. How well they catch other patterns, such as online or domestic fraud, is not measured.
- **Geography may still leak into B through `merchant_city_freq`.** It is the top SHAP feature for Random Forest B (0.39 of mean |SHAP|) and for CatBoost B and FT-Transformer B. Rare foreign cities may stand in for "international", as `zip_freq` did. The test year is spent, so this is reported here and not tested with another ablation.
- **The data is synthetic** (see [Data](#data)). Patterns reflect IBM's generator, so the numbers will not transfer directly to real card fraud.
- **2020 is left out.** It has 336,500 transactions and 0 frauds, where about 400 were expected, so its labels look missing. The most recent year therefore can't be evaluated, and 2019 is the test year.
- **The MLP and the cascade are scored on validation only.** Both were added after the test year was scored, so neither has a result on unseen data. Validation (2018) informed many choices, so a validation score can be optimistic. For the four main models without geography (B), it held on test (within 0.02), but the MLP and the cascade have no such check. The cascade's missed 95% target rests on one shift: two months and 151 frauds.
- **The live demo uses a sample.** It holds January 2019 (test) and January 2018 (validation). Headline metrics and PR curves are the full-year ones, but everything computed live, such as the threshold simulator and triage, uses the sample.
- **Scores are rankings, not probabilities.** Training undersamples normal transactions and the scores are not calibrated, so they are used to rank, with thresholds chosen on validation.
- **Hyperparameters were tuned on A and reused for B**, so the B models might improve with their own tuning.
- **The bootstrap resamples transactions, not cards** (200 resamples). Frauds on the same card are related, so the true uncertainty may be wider than the intervals shown.


## Add-on: feed-forward network (validation only)

A plain MLP was added after the test year was scored, to answer one question: does the FT-Transformer's architecture matter, or does any neural network land in the same place? **It is never scored on the 2019 test year**, because a second look at test after seeing the other results would turn test into a tuning set. Everything below is 2018 validation, compared with the other models' validation scores.

It uses the same protocol as the other four: the same features and sampling, the FT-Transformer's preprocessing and training loop (only the network differs), tuning on A (120 Optuna trials in under 2 hours, every trial trained with the final fixed-epoch recipe and scored on its last epoch), 3 seeds averaged, then a frozen refit on B.

| Model | Val PR-AUC (A) | Val PR-AUC (B) | B keeps |
|---|---|---|---|
| CatBoost | 0.864 | 0.480 | 56% |
| Random Forest | 0.716 | 0.483 | 67% |
| FT-Transformer | 0.533 | 0.424 | 80% |
| **MLP** | **0.455** | **0.161** | **35%** |
| Logistic regression | 0.152 | 0.020 | 13% |

- **The MLP is fourth on both variants.** Tuning lifted it from 0.405 to 0.455 on A (2 blocks of 512 units). Its seeds score 0.463, 0.442 and 0.432.
- **Without geography it falls much further than the FT-Transformer** (0.161 vs 0.424). With `is_international` available a plain network can lean on it. Without it, the remaining signal is likely in feature interactions, which the FT-Transformer's per-feature tokens and attention handle much better. So the FT-Transformer's architecture, not just "being a neural network", is what makes it competitive here. The comparison can't separate the tokens from the attention.
- The ranking is unchanged: trees > FT-Transformer > MLP > logistic regression.

The MLP appears in the dashboard's VAL-2018 view and never in the TEST view.

## Add-on: two-stage cascade (validation only)

Production fraud systems rarely run their heaviest model on every transaction. A cheap first stage ("System 1": fast, rough) screens everything, and the expensive model ("System 2") scores only what passes. The question: **how much traffic can a cheap gate keep away from CatBoost while keeping 95% of the frauds CatBoost catches on its own?**

- **Three gates, fixed in advance:** **R**, five hand rules from the EDA (new merchant, amount ≥ 2 SD above the card's norm, another transaction in the last hour, a recent error, online), plus `is_international` for variant A. **T**, a depth-3 decision tree trained on 2010–2017. **L**, the existing tuned logistic regression.
- **Stage 2** is the frozen CatBoost A or B with its existing threshold. Transactions the gate rejects rank below every scored one.
- **Leakage control:** each gate's cutoff and the winning gate are chosen on **January–June 2018** and reported **once** on **July–December 2018**. The 2019 test year is not used.

| Variant | Chosen gate | Sent to CatBoost | Recall kept (95% CI) | Target met? | All frauds caught: cascade vs alone | Cost vs CatBoost alone |
|---|---|---|---|---|---|---|
| A (with geography) | R: hand rules | 0.7% | 88.5% (86.4–90.3%) | **no** | 69.7% vs 78.8% | about 14× cheaper |
| B (geography removed) | L: logistic regression | 12.1% | 96.0% (94.2–97.3%) | yes | 46.7% vs 48.6% | about 3.8× cheaper |

"Recall kept" is relative to the frauds CatBoost alone catches. "All frauds caught" is the share of every July–December fraud.

- **With geography, the gate the first half chose broke in the second half.** From January to October 2018, every fraud was international in-store, so "international only" kept 100% of CatBoost's catches on January–June while sending it 0.7% of traffic. In November, 151 online and domestic frauds appeared, and the frozen rule missed them. The depth-3 tree would have kept 100% at 15% of traffic, about 4× cheaper, but that is hindsight: choosing it now would mean choosing on July–December.
- **This is one shift, not a trend.** It rests on two months and 151 frauds, and the 2019 test year is again entirely international in-store, so the rule would probably have held there. The gate is fragile to a change in fraud type, not proven to fail.
- **Without geography, only logistic regression works.** The rules and the tree could not drop any traffic on January–June and still keep 95%. Both describe training-era fraud (online, new merchants), while 2018 fraud was almost all in-store international. Logistic regression meets the target at 12% of traffic. Compiled to a dot product (0.15 µs per transaction, reproducing the sklearn scores exactly), it makes the cascade about 3.8× cheaper, at a cost of 0.056 PR-AUC (0.459 vs 0.515) and 26 of 1,344 frauds.
- **Serving matters.** Timed through sklearn's preprocessing, the same logistic regression costs 1.2 µs, more than CatBoost's ~1 µs, and the cascade looks 1.3× slower.
- **Takeaway:** a cascade pays off when stage 2 is expensive (a GPU model, external lookups, a human analyst). Its gate is a model too: it inherits shortcuts and needs drift monitoring.

Figure: [`cascade_tradeoff.png`](reports/figures/cascade_tradeoff.png). Tables: `reports/cascade_val_h1.csv` (choice), `reports/cascade_val_h2.csv` (report), `reports/cascade_latency.csv`, `reports/cascade_tree_rules.txt`.

## Dashboard: FRAUD-OPS

A fraud operations console in the style of a trading terminal. FastAPI serves the data, and the frontend is Preact + htm + D3 loaded as ES modules, so there is no build step. It serves only scores the notebooks already saved and never re-scores a split, so the 2019 test year stays sealed until notebook 08 has scored it once.

```bash
python scripts/build_dashboard_data.py --split val    # validation year 2018
python scripts/build_dashboard_data.py --split test   # test year 2019, from notebook 08's saved scores
uvicorn api.main:app --port 8000                      # open http://localhost:8000
```

| Key | Screen | What it does |
|---|---|---|
| 1 | TAPE | Replays the year live (server-sent events; the static demo replays its January sample in the browser instead): a transaction tape, an alert queue whose labels arrive after a delay, alerts per hour, and feature drift (PSI vs training) |
| 2 | HUNT | Beat the model: judge 10 transactions as fraud or legit, with the card's recent history, then see every model's verdict and the SHAP reasons |
| 3 | CASES | Card attack files: a timeline of one stolen card with risk score, time to detection and dollars lost before the first catch, plus SHAP for any point |
| 4 | TRIAGE | One shift with a limited investigation budget: pick alerts, then compare your dollars recovered with ranking by score, by score × amount, and with hindsight |
| 5 | SHORTCUT | Switches geography off and shows test PR-AUC fall from 0.873 to 0.481 (validation: 0.864 to 0.480): the project's main finding |
| 6 | LAB | PR curves, model board, threshold simulator and per-segment metrics |
| 7 | CASCADE | Validation only: slide the share of traffic a cheap gate sends to CatBoost and watch catches kept, fraud caught and compute; see 2018's fraud mix change in November |

The LEDGER menu switches between the 2019 test year and the 2018 validation year. The validation view also has the ablation variants, the MLP and the cascade, none of which has a test score. `M` cycles the model, `T` switches between amber and green phosphor, and `?` opens help. API docs are at `/docs` when the FastAPI server is running (not on the static demo).

## Run it with Docker

No Python, no Kaggle download and no training needed. Either command serves the full 2019 test year on http://localhost:8000. The 2018 validation view (the MLP, the ablation variants and the cascade) is available in the static demo and when running from source, not in these Docker images.

```bash
docker run --rm -p 8000:8000 ghcr.io/karenemad-1/ibm-credit-card-fraud-detection:latest   # published by CI
docker compose up --build                                                                 # built from this repo
```

The container holds about 1 GiB in memory. The data and models come from a [GitHub Release](https://github.com/KarenEmad-1/ibm-credit-card-fraud-detection/releases/tag/demo-data-v1) of derived files only, never the raw CSV.

| Design choice | Why |
|---|---|
| Multi-stage build: frontend, dependencies, tests, data bundle, runtime | Build tools and test packages stay out of the final image |
| Base images pinned by digest, Python packages by hash, the data bundle by SHA-256 | A rebuild uses the same inputs, and a changed download fails the build |
| Preact, D3 and fonts copied into the image | The page works with no CDN at runtime |
| Unprivileged user, and a read-only filesystem under Compose | The app only reads, so it cannot modify its own code or data |
| `/health` answers only once the data is loaded | The host sends no traffic to an app that is still starting |

## CI and deployment

[`ci.yml`](.github/workflows/ci.yml) runs on every push:

1. **Lint** with Ruff.
2. **Test:** pytest runs inside the image's own `test` stage, with the same OS, Python and locked packages as production.
3. **Image:** builds the full image and runs [`smoke_test.py`](scripts/smoke_test.py) against it. The test checks the headline PR-AUC (0.4808), the alert count, that SHAP contributions add up to the saved score, and that the live replay streams. On `main`, the image is then published to GHCR.
4. **Sample:** builds the image that [`render.yaml`](render.yaml) describes and smoke-tests it under a hard 512 MB limit with no swap.
5. **Static site:** exports the dashboard from that image and compares it with the running API, request by request ([`check_static_site.mjs`](scripts/check_static_site.mjs)). On `main`, the site is then published to GitHub Pages.

**Live demo.** GitHub Pages runs no Python, so the live demo is a static copy of the dashboard. [`export_static_site.py`](scripts/export_static_site.py) saves the scores, segments and SHAP explanations through the API's own code, and [`static-backend.js`](dashboard/js/static-backend.js) does the rest in the browser: replay, threshold simulator, triage and card timelines. SHAP is precomputed for about 3,100–3,400 transactions per year, so the game draws from those. The FastAPI service itself runs only locally, from the Docker image above. There is no hosted API. [`render.yaml`](render.yaml) is a Render blueprint that CI builds and tests under a 512 MB limit; it is not deployed.

**Sample mode.** The full test year does not fit in 512 MB or in a browser page, so the sample image and the live demo use a sample bundle: January 2019 of the test year (146,097 transactions, 203 frauds) and January 2018 of the validation year (146,357 transactions, 145 frauds), where the MLP appears. The headline metrics and PR curves there are still the full-year ones. Everything computed live, such as the threshold simulator and triage, uses the sample, and the dashboard shows a SAMPLE DATA banner.

## Project structure

```
├── data/
│   ├── raw/                  # Kaggle CSVs (not committed, see data/README.md)
│   └── cache/                # generated Parquet files and saved scores (not committed)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_features_split.ipynb
│   ├── 03_feature_selection.ipynb
│   ├── 04_traditional_models.ipynb   # logistic regression, Random Forest
│   ├── 05_catboost.ipynb
│   ├── 06_ft_transformer.ipynb
│   ├── 07_ablations.ipynb            # geography, user snapshots, segments
│   ├── 08_final_evaluation.ipynb     # single test-year scoring, bootstrap CIs, SHAP
│   ├── 09_mlp.ipynb                  # add-on: feed-forward network, validation only
│   └── 10_cascade.ipynb              # add-on: fast gate + CatBoost cascade, validation only
├── src/
│   ├── data.py               # loading, cleaning, Parquet caching, checked user/card joins
│   ├── features.py           # split definition, leakage-safe feature engineering, encoders
│   ├── modeling.py           # sampling, preprocessing, shared model helpers
│   ├── evaluation.py         # one metric protocol for every model (PR-AUC, recall@precision)
│   ├── ft_transformer.py     # FT-Transformer written directly in PyTorch
│   ├── mlp.py                # MLP trained with the FT-Transformer's loop
│   ├── cascade.py            # stage-1 gates (rules, depth-3 tree) and cascade metrics
│   └── final_models.py       # frozen training recipes reused by notebooks 07-09
├── reports/
│   ├── figures/              # PR curves, SHAP plots, EDA figures
│   ├── best_params_*.json    # tuned hyperparameters
│   ├── optuna_trials_*.csv   # full tuning histories
│   ├── val_metrics_*.csv     # validation results per model and ablation
│   └── test_*.csv            # test-year metrics, bootstrap CIs, paired differences
├── api/
│   ├── main.py               # FastAPI app, serves the dashboard
│   ├── store.py              # in-memory saved scores, loaded once at startup
│   └── routers/              # performance, replay (SSE), play (game/triage), transactions
├── dashboard/                # Preact + htm + D3 frontend, no build step
├── scripts/
│   ├── build_dashboard_data.py   # gathers saved scores into the dashboard's data
│   ├── package_demo_assets.py    # packs the demo data and models for a GitHub Release
│   ├── smoke_test.py             # checks a running server, used by CI
│   ├── export_static_site.py     # builds the GitHub Pages demo
│   └── check_static_site.mjs     # compares the demo with the API
├── tests/
│   ├── test_leakage.py       # truncation, brute-force recount and encoder leakage tests
│   └── test_cascade.py       # cutoff choice and cascade metrics on hand-made arrays
├── .github/workflows/ci.yml  # lint, test, build, smoke test, publish
├── deploy/nginx.conf         # optional proxy for testing the live replay
├── Dockerfile
├── docker-compose.yml
├── render.yaml               # 512 MB sample image settings, used by CI
├── environment.yml
├── requirements.txt          # full project (notebooks)
├── requirements-serve.lock   # hashed packages for the image
└── LICENSE
```

## Setup

```bash
conda env create -f environment.yml
conda activate fraud-detection
python -m ipykernel install --user --name fraud-detection
```

Run the leakage tests with `pytest tests/`. They use synthetic data and take a few seconds, plus one check on the real data that runs once the cache exists.

Download the data as described in [`data/README.md`](data/README.md), then run the notebooks in order. The first load parses the 2.3 GB CSV (about 2 minutes) and caches it as Parquet. Later loads take seconds.

## Data

[Credit Card Transactions](https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions) by Erik Altman (IBM), on Kaggle. The data is **synthetic**: patterns reflect the generator, so results won't transfer directly to real fraud.

**Licences.** The code is MIT ([`LICENSE`](LICENSE)). The data comes from IBM's TabFormer project under Apache-2.0 ([`licenses/`](licenses/)); every data bundle and the static demo include its `NOTICE`. The Docker image and the static demo ship the licences of Preact, htm, D3 and the JetBrains Mono and VT323 fonts in `vendor/licenses/`.
