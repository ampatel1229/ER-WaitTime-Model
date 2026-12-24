# ER wait time simulator

A Streamlit dashboard for exploring how emergency department staffing, capacity and demand relate to simulated wait times. Change a scenario, compare two regression models, and see where the estimate falls among past simulated visits at the selected hospital.

**Educational use only.** The estimates come from simulated records. Do not use them to make medical, triage or staffing decisions.

![The scenario simulator showing model estimates and the distribution of waits for one hospital](docs/dashboard.png)

## Run locally

Use Python 3.14. Run these commands from the repository root in a macOS or Linux terminal.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_er_wait_time.py
python -m streamlit run app.py
```

On Windows, create the environment with `py -3.14 -m venv .venv` and activate it in PowerShell with `.venv\Scripts\Activate.ps1`. Then run the same three commands beginning with `python -m pip`.

Open [localhost:8501](http://localhost:8501). Training generates the model bundles and metrics in `models/` and the evaluation figures in `plots/`. On subsequent launches, run only `python -m streamlit run app.py`. Retrain after changing the data, features or package versions. If Streamlit reports missing artifacts, run the training command and refresh the page.

## Explore the dashboard

- **Simulator** — Choose a hospital and arrival time, set triage, then change available staff, occupied beds, queue length or recent arrivals. Estimates refresh automatically. Select either model to move its marker on the hospital histogram. Reset restores that hospital’s defaults.
- **Visit patterns** — Compare mean waits across triage and occupancy groups for all six hospitals. Exactly 50%, 70% and 85% belong to the higher band. The final band includes 100%.
- **Model performance** — Review held-out scores, switch between observed-versus-estimated plots and inspect the forest’s feature importance. The importance chart describes how the model splits the data. It does not show causal effects.

## Data and evaluation

The training script uses two CSVs supplied with the project. `er_wait_times.csv` contains 20,000 simulated visits in 2025. `hospitals_reference.csv` defines six hospital profiles, including capacity and baseline staffing. The target is `wait_time_minutes`. The app uses no live patient feeds.

A reproducible random split (seed 42) assigns 16,000 visits to training and 4,000 to testing. Preprocessors and hospital-specific ranges are fitted on the training rows. Both models derive time and workload features from the same arrival inputs at training and prediction time.

| Model | MAE (min) | RMSE (min) | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | 9.53 | 12.06 | 0.946 |
| Random Forest | 10.30 | 12.95 | 0.937 |

The simulator initially selects the lower-RMSE model. Linear Regression uses separate effects for hospital, triage level, hour, weekday and month. Random Forest uses 250 trees. Both use patients per staff member to describe workload, which stays defined at zero patient load.

**Interpretation and limits**

- The default scenario produces about 84.4 minutes with Linear Regression and 88.2 with Random Forest. MAE describes average absolute error across the test set. It is not a confidence interval for one visit.
- All reported metrics, plots and app results use the same prediction function. Negative estimates are floored at zero. When both occupied beds and queue length are zero, the simulator assigns zero queue time by assumption. That case falls outside the observed data.
- Warnings identify values outside the selected hospital’s training ranges. A combination of individually familiar values can still be unusual. The estimate is an extrapolation when inputs exceed those ranges.
- Both partitions contain visits from the same six simulated hospitals. These scores do not measure performance at new hospitals or on future real visits. The split was also used to compare model versions.

## Tests and repository layout

After training, run the tests from the project root.

```bash
python -m unittest discover -s tests -v
```

GitHub Actions installs the dependencies, trains both models and runs the tests on pushes and pull requests.

| Path | Purpose |
| --- | --- |
| `app.py`, `dashboard.css`, `pulse.svg` | Streamlit interface, chart rendering and visual styling |
| `train_er_wait_time.py` | Data checks, feature engineering, model fitting, scoring and plots |
| `prediction_bundle.py` | Shared prediction rules for the saved estimators |
| `tests/` | Model, data and Streamlit interaction tests |
| `.streamlit/config.toml` | Dashboard theme and local settings |

The repository excludes generated model binaries, training output, unrelated CSVs, environments, caches and local secrets. Generate your own bundles from the included data. Only load joblib files you trust.
