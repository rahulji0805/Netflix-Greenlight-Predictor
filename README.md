# Netflix Greenlight Predictor

Will a Netflix title reach **IMDb 7.0+**? This project answers from facts known *before release* (genre, runtime, country, rating, cast, director), explains each prediction, and tests how far the answer can be trusted.

By **Rahul Bhukal**. Built for the Data Science track of *Road to Internfair*, UDGAM'27 (E-Cell IIT Guwahati).

## Results

<!-- RESULTS -->
5,368 titles, 42 features, 38.6% hits. Test set: 1,074 titles.

| Model | accuracy | precision | recall | f1 | auc | MAE |
| --- | --- | --- | --- | --- | --- | --- |
| Always 'not a hit' / average score | 0.615 | 0.000 | 0.000 | 0.000 | 0.500 | 0.947 |
| Logistic / Ridge (baseline) | 0.707 | 0.608 | 0.671 | 0.638 | 0.760 | 0.817 |
| LightGBM | 0.716 | 0.617 | 0.693 | 0.653 | 0.785 | 0.746 |

LightGBM F1 minus logistic F1, 95% bootstrap interval: [-0.008, +0.040]. The interval includes 0, so the two models are **not clearly different** on this test set.

### Honesty checks

| Experiment | accuracy | precision | recall | f1 | auc | test_hit_rate | test_titles |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Clean model (random split) | 0.716 | 0.617 | 0.693 | 0.653 | 0.785 | 0.385 | 1074 |
| Leaky: + votes, TMDB score, popularity | 0.804 | 0.725 | 0.795 | 0.758 | 0.895 | 0.385 | 1074 |
| Without title_age | 0.697 | 0.595 | 0.674 | 0.632 | 0.765 | 0.385 | 1074 |
| People counts from earlier years only | 0.718 | 0.619 | 0.698 | 0.656 | 0.783 | 0.385 | 1074 |
| Time split: train < 2020, test 2020+ | 0.722 | 0.534 | 0.630 | 0.578 | 0.781 | 0.303 | 1735 |
| Time split without title_age | 0.715 | 0.521 | 0.693 | 0.595 | 0.778 | 0.303 | 1735 |

F1 depends on the test hit rate, so compare rows with different `test_hit_rate` by AUC.

### Greenlight test

| name | hit_probability | predicted_imdb |
| --- | --- | --- |
| Dead Dial | 0.639 | 6.978 |
| Back Bench Coaching | 0.520 | 6.814 |

Greenlight: **Dead Dial**

![Genres](reports/figures/2_genre_hit_rate.png)
![SHAP](reports/figures/6_shap.png)
<!-- /RESULTS -->

### Bonus: LLM hook score

Qwen2.5-0.5B rated 500 synopses. F1 moved from 0.573 to 0.585 in repeated cross-validation, a gain of 0.012 against a spread of 0.025 between folds. That is noise, not a clear gain. Details are in the [notebook](notebooks/Netflix_Greenlight_Predictor.ipynb).

## What is different here

| Question | How it is answered |
|---|---|
| Is the score inflated by leakage? | The same model is trained with and without post-release columns |
| Does it work on *future* titles? | Train on older titles, test on the newest, with people counts from earlier years only |
| Is LightGBM really better than logistic regression? | Bootstrap interval on the F1 gap |
| Does "70% chance" mean 70%? | Calibrated probabilities, Brier score, calibration plot |
| Why this verdict? | SHAP values for every prediction, computed in the browser and tested against Python |
| Does an LLM's opinion of the synopsis help? | `hook_score` from a local model, compared with repeated cross-validation |

## Run it

```bash
pip install -r requirements.txt
python -m greenlight download   # or copy titles.csv and credits.csv into data/
python -m greenlight train      # figures, results.json, README results, website data
python -m greenlight site       # the 3D website, on http://localhost:8000
```

Optional LLM bonus, runs on the CPU: `pip install torch transformers && python -m greenlight hook`

**Live demo:** push the repo, then Settings > Pages > deploy from branch, folder `/docs`. There is no server: the trees run in the browser.

Tests: `pip install -r requirements-dev.txt && python -m pytest`

## Layout

```
greenlight/   data, features, models, pipeline, plots, site export, hook (LLM bonus)
docs/         the 3D website: Three.js stage, and LightGBM + exact TreeSHAP in plain JavaScript
ideas.json    the two show ideas used in the greenlight test
notebooks/    self-contained submission notebook, with results
slides/       presentation
tests/        unit and end-to-end tests on synthetic data
reports/      figures and results.json
```

## Limitations

- An IMDb score is not viewership or profit.
- The data is one snapshot (July 2022) of what was still on Netflix. Old titles that survive there are probably the better ones, so `title_age` can mislead for new shows.
- Script, budget and marketing are not in the data.
- These are correlations. Adding a genre to a show does not cause a better score.

Data: [Netflix TV Shows and Movies](https://www.kaggle.com/datasets/victorsoeiro/netflix-tv-shows-and-movies) on Kaggle, collected from JustWatch. Not included in this repo.
