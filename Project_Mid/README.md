# Mine injury risk: will this mine have an injury next quarter?

A machine learning project for the [Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) midterm. It uses public data from the US Mine Safety and Health Administration (MSHA) to estimate how likely an active mine is to report at least one injury in the following quarter.

## The problem

Safety teams and inspectors can't visit every mine every quarter. If they could tell which mines are more likely to have an injury soon, they could spend their limited attention where it counts.

So the question is: given what we know about a mine up to the end of quarter t, what is the probability that it has at least one injury incident in quarter t+1? The model returns a number between 0 and 1. The API also turns that number into a risk level (low, medium, high) and shows which kinds of information pushed the score up.

One row in the data is one active mine in one quarter. The label is 1 if the mine reported at least one injury (MSHA degree-of-injury codes 01 to 06) in the next quarter. About 6 to 7% of mine-quarters are positive, so accuracy is a poor measure and I use ROC-AUC, PR-AUC and "how many incidents are caught if we look at the top 10% of mines" instead.

## Data

All data comes from the [MSHA open government data](https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp) page. The files are pipe-delimited text.

| Dataset | Used for |
|---|---|
| Mines | mine type, coal or metal, state |
| MinesProdQuarterly | hours worked, employees, production per quarter |
| Accidents | injury counts per quarter (the target and the injury history features) |
| Inspections, Violations, PersonalHealthSamples, NoiseSamples, QuartzSamples, CoalDustSamples | tested as extra features in the notebook, not in the final model |

The raw data is not stored in the repository. `download_data.py` fetches it. The numbers in this README and in the notebook come from the snapshot I downloaded in November 2026; MSHA updates the files, so a later download can differ slightly.

## What I found

The model uses 24 features built from the previous eight quarters: injury counts and trends, hours and employees, and basic mine profile. The data is split by time (train 2010 to 2021, validation 2022 to 2023, test 2024 to mid 2026), so the test set looks like a real forecast.

Models compared on the validation set (the first row is a simple rule, "injuries in the last 4 quarters"):

| Model | PR-AUC | ROC-AUC | Injuries caught in top 10% |
|---|---|---|---|
| Baseline rule | 0.409 | 0.788 | 53.6% |
| Logistic Regression | 0.524 | 0.896 | 60.7% |
| Random Forest | 0.529 | 0.898 | 61.4% |
| Gradient boosting | 0.531 | 0.899 | 61.7% |

Gradient boosting won, but only by a little. The differences between the three models are smaller than the year-to-year variation, so most of the predictive power comes from the features, not the algorithm. I kept gradient boosting (scikit-learn `HistGradientBoostingClassifier`) with sigmoid calibration.

On the test set (109,656 mine-quarters, 6.3% positive):

| Metric | Result | 95% interval |
|---|---|---|
| ROC-AUC | 0.896 | 0.891 to 0.901 |
| PR-AUC | 0.518 | 0.497 to 0.543 |
| Injuries caught in the top 10% of mines | 60.9% | 59.6% to 62.7% |

If a safety team looked only at the 10% of mines with the highest scores, they would find about 61% of the next quarter's injuries, and about 38% of those flagged mines really have one. The three risk levels in the API are based on the validation scores, and this is how they behave on the test data:

| Risk level | Share of mines | Mines that had an injury |
|---|---|---|
| High (top 10% of scores) | 10% | 38% |
| Medium (70th to 90th percentile) | 20% | 8.1% |
| Low (below the 70th percentile) | 70% | 1.2% |

Overfitting and underfitting were checked in the notebook (bigger and smaller models, stronger and weaker regularization, a learning curve, time-based cross-validation, and a run with shuffled labels, which came out at chance level, so there is no sign of leakage).

### A result I did not expect

I tried adding inspection and violation history (a proxy for how well a mine follows safety rules), environmental samples (dust, noise, quartz, personal health) and static mine attributes. They barely helped: validation PR-AUC went from 0.5313 to at most 0.5325, far below the improvement of 0.005 I had decided in advance would count as useful. Once injury history and mine size are known, they already carry most of the information.

That means this model cannot tell us that fewer violations or better compliance leads to lower risk, and I did not build a "what if we fix X" simulation because the data would not support it. The explanations the API gives are about how the model works, not about what to change on site.

## Repository layout

```
Project_Mid/
  README.md
  notebook.ipynb            EDA, feature work, model comparison, tuning, final metrics
  download_data.py          downloads the MSHA datasets into data/
  features.py               builds the 24 features from the raw data
  train.py                  trains the final model and writes model/
  predict.py                risk for one mine (module and command line)
  explain.py                risk level and explanation (module and command line)
  app.py                    FastAPI service
  model/model.joblib        trained model (small, committed)
  model/metrics.json        validation and test metrics
  model/final_config.json   hyperparameters chosen in the notebook, read by train.py
  example_request.json      sample request body for the API
  requirements.txt          packages for training and the API
  requirements-notebook.txt requirements.txt plus Jupyter and plotting packages
  Dockerfile, .dockerignore
```

## Running it

You need Python 3.11 or newer. All commands run from the `Project_Mid` folder.

### 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If you use [uv](https://docs.astral.sh/uv/), `uv venv` followed by `uv pip install -r requirements.txt` does the same.

### 2. Try the API right away

The trained model is in the repository, so you can skip the data and the training and go straight to the API:

```bash
uvicorn app:app --port 8000
```

Open http://localhost:8000/docs for the interactive documentation, or send the example request from a second terminal:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @example_request.json
```

The example is a real mine (ID 401808) in the latest quarter of the data. The response contains the risk, its level, the effect of each feature group and a comparison with other mines. An abbreviated version:

```json
{
  "risk": 0.4001,
  "level": "high",
  "level_definition": "top 10% of scores among active mines",
  "level_actual_rate": 0.38,
  "factor_groups": [
    {"group": "Size and workload", "effect": 0.337},
    {"group": "Injury history", "effect": 0.307},
    {"group": "Mine profile", "effect": 0.029}
  ],
  "highlights": [
    {"label": "Injuries in the last 8 quarters", "value": 5.0, "average": 0.89, "higher_than_pct": 97.0}
  ],
  "note": "This explains how the model computes the score and shows association, not cause and effect. ..."
}
```

`effect` is how much the score changes when that group of features is replaced with the values of a typical active mine. The effects depend on each other, so they should not be added up. A request with a missing or invalid field returns HTTP 422 with the name of the field.

### 3. Download the data

For training and the command-line tools you only need three datasets (about 530 MB once extracted):

```bash
python download_data.py Mines MinesProdQuarterly Accidents
```

Running `python download_data.py` with no arguments downloads all nine datasets, about 3.6 GB extracted. That is only needed to re-run the full notebook. Files that already exist are skipped, so it is safe to run again.

### 4. Train the model

```bash
python train.py
```

This takes about 20 seconds. It rebuilds the features, trains on 2010 to 2021, calibrates on 2022 to 2023, reports the validation and test metrics, and writes `model/model.joblib` and `model/metrics.json`. The hyperparameters come from `model/final_config.json`, the configuration chosen in the notebook. It also compares the test numbers with the ones recorded there. With the same data snapshot I used the differences are 0.00000. MSHA refreshes these files from time to time: when I re-ran everything on a fresh download the test set had 109,722 rows instead of 109,656 and the metrics moved by less than 0.0001, so expect tiny differences rather than identical digits.

### 5. Score a mine from the command line

```bash
python predict.py --mine-id 401808
python explain.py --mine-id 401808
```

Both build features from the raw data for the latest quarter available (2026 Q3 at the time of writing) and score the mine for the next quarter. `explain.py` also prints the risk level and the explanation. A mine that is not active in the latest quarter gets a clear message instead of a score.

### 6. The notebook

```bash
pip install -r requirements-notebook.txt
python download_data.py          # all nine datasets
jupyter lab
```

Open `notebook.ipynb` and run it from the top. A full run from top to bottom took about 45 minutes on my machine, and most of that is the iteration 2 experiments (the extra feature groups, over/underfit checks and time-based cross-validation). It also needs several GB of free memory while the large Violations and Coal Dust files are loaded.

### 7. Docker

```bash
docker build -t mine-risk .
docker run -p 8000:8000 mine-risk
```

Then use the same `curl` commands as in step 2 against http://localhost:8000. The image contains only the code and `model/`, not the raw data, so it can score requests but not run `predict.py --mine-id`.

## Limitations

- The model describes association, not cause and effect. Large mines score high mostly because they have more workers and more hours, which no safety program can change.
- The data is from US mines under US regulations (30 CFR). Transferring the model to mines in other countries, with different reporting rules and mine populations, would need new data and a new check.
- It only applies to active mines (hours worked above zero). Mines that did not report in a quarter are treated as zero injuries in the lag features.
- The latest quarter is probably not complete. In 2026 Q3, 12,027 mines had reported, compared with 12,495 in 2026 Q2, so a few small mines may be missing.
- Performance dropped slightly in the newest data (PR-AUC around 0.53 for 2022 to 2024, 0.50 to 0.51 for 2025 and 2026). It is worth monitoring and retraining.
- The test set was opened a few times (after the first model, after the extra-features experiment, and to check that `train.py` reproduces the notebook). I made no modeling choices from those numbers, but the figures are still slightly more optimistic than a test set used once.
- Environmental samples are taken from a selected group of mines, not randomly. Some of what they would predict is "this mine is being watched", not "this mine is dangerous", so I did not read much into them.
- Injuries of workers (age, experience, job) are not in the public data. The model knows nothing about people, only about mines.
- The Docker steps follow the Dockerfile but I have not built the image on my own machine yet.

## How this was made

I worked on this project together with Claude (Anthropic's AI assistant). Claude helped me explore the MSHA data, choose the problem framing, design the leakage checks and the time-based split, write and review the code, and draft this README. We went step by step, with an explanation and my approval before each step. If something in this write-up looks off, the notebook and `train.py` are the source of truth.
