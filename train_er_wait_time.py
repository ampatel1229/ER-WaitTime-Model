"""Fit both models on simulated visits and save reproducible holdout results."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prediction_bundle import PredictionBundle

SCRIPT_DIR = Path(__file__).resolve().parent
VISITS_CSV = SCRIPT_DIR / "er_wait_times.csv"
HOSPITALS_CSV = SCRIPT_DIR / "hospitals_reference.csv"
TARGET_COL = "wait_time_minutes"
MODEL_DIR = SCRIPT_DIR / "models"
PLOTS_DIR = SCRIPT_DIR / "plots"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
MODEL_LR_BUNDLE_PATH = MODEL_DIR / "er_wait_lr_bundle.joblib"
MODEL_RF_BUNDLE_PATH = MODEL_DIR / "er_wait_rf_bundle.joblib"
PATHS = {"lr": MODEL_LR_BUNDLE_PATH, "rf": MODEL_RF_BUNDLE_PATH}
NAMES = {"lr": "Linear Regression", "rf": "Random Forest"}
RANDOM_STATE = 42
INPUTS = {
    "doctors_on_shift": "Doctors",
    "nurses_on_shift": "Nurses",
    "occupied_beds": "Occupied beds",
    "queue_length": "Queue length",
    "patients_arrived_last_hour": "Arrivals in the last hour",
    "triage_level": "Triage level",
}
VISIT_REQUIRED_COLUMNS = {"hospital_id", "timestamp", TARGET_COL, *INPUTS}
HOSPITAL_REQUIRED_COLUMNS = {
    "hospital_id",
    "hospital_name",
    "hospital_size",
    "total_beds",
    "trauma_level",
    "base_doctors",
    "base_nurses",
}
FEATURES = [
    *INPUTS,
    "bed_occupancy_rate",
    "hospital_id",
    "hour_of_day",
    "day_of_week",
    "month",
    "is_weekend",
    "is_flu_season",
    "patients_per_staff",
]
OCCUPANCY_LABELS = ["Under 50%", "50–<70%", "70–<85%", "85–100%"]


def occupancy_bands(rates: pd.Series) -> pd.Series:
    """Use inclusive lower edges, including exactly 50%, 70% and 85%."""
    if not rates.between(0, 1).all():
        raise ValueError("Bed occupancy must be between 0 and 1.")
    return pd.cut(rates, [0, 0.5, 0.7, 0.85, np.inf], right=False, labels=OCCUPANCY_LABELS)


def validate_visits(df: pd.DataFrame) -> None:
    for col, label in INPUTS.items():
        values = pd.to_numeric(df[col], errors="coerce")
        minimum = 1 if col in ("doctors_on_shift", "nurses_on_shift", "triage_level") else 0
        if values.isna().any() or (values % 1 != 0).any() or (values < minimum).any():
            raise ValueError(f"{label} must be a whole number of at least {minimum}.")
    if (df.triage_level > 5).any():
        raise ValueError("Triage level must be between 1 and 5.")
    if (df.occupied_beds > df.total_beds).any():
        raise ValueError("Occupied beds cannot exceed the hospital's capacity.")
    if pd.to_datetime(df.timestamp, errors="coerce").isna().any():
        raise ValueError("A valid arrival date and time are required.")


def load_data(visits_path: Path = VISITS_CSV, hospitals_path: Path = HOSPITALS_CSV) -> pd.DataFrame:
    visits = pd.read_csv(visits_path)
    hospitals = pd.read_csv(hospitals_path)
    for table, required, path in [
        (visits, VISIT_REQUIRED_COLUMNS, visits_path),
        (hospitals, HOSPITAL_REQUIRED_COLUMNS, hospitals_path),
    ]:
        missing = required - set(table.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    if hospitals.hospital_id.duplicated().any() or hospitals.hospital_id.isna().any():
        raise ValueError("Each hospital needs a unique hospital_id.")
    if not hospitals.total_beds.gt(0).all():
        raise ValueError("Hospital capacity must be positive.")
    # Only use arrival-time measurements and the canonical hospital reference.
    df = visits[sorted(VISIT_REQUIRED_COLUMNS)].merge(
        hospitals, on="hospital_id", how="left", validate="many_to_one"
    )
    if df.hospital_name.isna().any():
        raise ValueError("Visit has an unknown hospital_id.")
    validate_visits(df)
    if not np.isfinite(df[TARGET_COL]).all() or (df[TARGET_COL] < 0).any():
        raise ValueError("Training wait times must be finite and nonnegative.")
    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive features from raw measurements with the same precision in both paths."""
    frame = df.copy()
    dt = pd.to_datetime(frame.timestamp).dt
    frame["hour_of_day"] = dt.hour
    frame["day_of_week"] = dt.dayofweek
    frame["is_weekend"] = (dt.dayofweek >= 5).astype(int)
    frame["month"] = dt.month
    frame["is_flu_season"] = dt.month.isin([1, 2, 3, 11, 12]).astype(int)
    frame["bed_occupancy_rate"] = frame.occupied_beds / frame.total_beds
    # Staff counts are positive. This remains defined even with zero patients.
    frame["patients_per_staff"] = (frame.occupied_beds + frame.queue_length) / (
        frame.doctors_on_shift + frame.nurses_on_shift
    )
    return frame


def preprocess_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return add_engineered_features(df)[FEATURES], df[TARGET_COL]


def row_from_input_dict(input_dict: dict) -> pd.DataFrame:
    hospitals = pd.read_csv(HOSPITALS_CSV).set_index("hospital_id", drop=False)
    hospital_id = input_dict.get("hospital_id", hospitals.index[0])
    if hospital_id not in hospitals.index:
        raise ValueError(f"Unknown hospital_id: {hospital_id!r}")
    row = hospitals.loc[hospital_id].to_dict()
    defaults = {
        "timestamp": "2025-06-15 14:30:00",
        "occupied_beds": round(row["total_beds"] * 0.75),
        "queue_length": 8,
        "patients_arrived_last_hour": 5,
        "triage_level": 3,
        "doctors_on_shift": row["base_doctors"],
        "nurses_on_shift": row["base_nurses"],
    }
    row.update({k: input_dict.get(k, v) for k, v in defaults.items()})
    frame = pd.DataFrame([row])
    for field in INPUTS:
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    validate_visits(frame)
    return frame


def preprocess_single_row(
    df_row: pd.DataFrame, feature_columns: list[str] | None = None
) -> pd.DataFrame:
    return add_engineered_features(df_row)[feature_columns or FEATURES]


def training_ranges(train: pd.DataFrame) -> dict:
    """Capture per-hospital observed ranges exclusively from training rows."""
    ranges = {}
    for hospital_id, rows in train.groupby("hospital_id"):
        dates = pd.to_datetime(rows.timestamp).dt.date
        limits = {k: [int(rows[k].min()), int(rows[k].max())] for k in INPUTS}
        limits["date"] = [str(dates.min()), str(dates.max())]
        ratios = rows.patients_per_staff
        limits["patients_per_staff"] = [float(ratios.min()), float(ratios.max())]
        ranges[hospital_id] = limits
    return ranges


def range_warnings(row: pd.Series, ranges: dict) -> list[str]:
    limits = ranges[row.hospital_id]
    messages = []
    for field, label in INPUTS.items():
        low, high = limits[field]
        if not low <= row[field] <= high:
            messages.append(f"{label} ({row[field]}) outside {low}–{high}")
    start, end = limits["date"]
    if not start <= str(pd.Timestamp(row.timestamp).date()) <= end:
        messages.append(f"Visit date outside {start} to {end}")
    low, high = limits["patients_per_staff"]
    if not low <= row.patients_per_staff <= high:
        messages.append(
            f"Patients per staff member ({row.patients_per_staff:.2f}) outside {low:.2f}–{high:.2f}"
        )
    return messages


def load_model_bundle(model: str = "rf") -> PredictionBundle:
    if model not in PATHS:
        raise ValueError("Choose 'lr' or 'rf'.")
    path = PATHS[model]
    if not path.exists():
        raise FileNotFoundError("Run python train_er_wait_time.py before predicting.")
    bundle = joblib.load(path)
    if bundle.feature_columns != FEATURES or not hasattr(bundle, "training_ranges"):
        raise ValueError("Outdated model. Run python train_er_wait_time.py again.")
    return bundle


def predict_wait_time(
    input_dict: dict, bundle: PredictionBundle | None = None, model: str = "rf"
) -> float:
    bundle = bundle or load_model_bundle(model)
    frame = add_engineered_features(row_from_input_dict(input_dict))
    messages = range_warnings(frame.iloc[0], bundle.training_ranges)
    if messages:
        warnings.warn(". ".join(messages), UserWarning, stacklevel=2)
    return float(bundle.predict(frame)[0])


def fit_bundle(key: str, train: pd.DataFrame, target: pd.Series, ranges: dict) -> PredictionBundle:
    # A linear fit needs separate effects for each triage level and hour. Hospital
    # ID and occupancy already encode capacity, so skip the duplicate bed count.
    if key == "lr":
        numeric = [
            "bed_occupancy_rate",
            "queue_length",
            "patients_arrived_last_hour",
            "doctors_on_shift",
            "nurses_on_shift",
            "patients_per_staff",
        ]
        categorical = ["hospital_id", "triage_level", "hour_of_day", "day_of_week", "month"]
        regressor = LinearRegression()
        scaler = StandardScaler()
    else:
        categorical = ["hospital_id"]
        numeric = [k for k in FEATURES if k not in categorical]
        regressor = RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        )
        scaler = "passthrough"
    prep = ColumnTransformer(
        [
            ("num", scaler, numeric),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ]
    )
    regressor.fit(prep.fit_transform(train), target)
    return PredictionBundle(prep, regressor, FEATURES, NAMES[key], ranges)


def evaluate_model(y: pd.Series, estimates: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y, estimates)),
        "rmse": float(np.sqrt(mean_squared_error(y, estimates))),
        "r2": float(r2_score(y, estimates)),
    }


def save_plots(y, predictions, importance):
    os.environ.setdefault("MPLCONFIGDIR", str(SCRIPT_DIR / ".matplotlib-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#cbd5e1",
            "text.color": "#15344a",
            "axes.labelcolor": "#334d63",
            "xtick.color": "#496077",
            "ytick.color": "#496077",
            "font.size": 11,
        }
    )
    for key, values in predictions.items():
        fig, ax = plt.subplots(figsize=(6.4, 5), layout="constrained")
        ax.scatter(y, values, s=10, alpha=0.25, color="#087d80", edgecolors="none")
        top = max(y.max(), values.max()) * 1.04
        ax.plot([0, top], [0, top], "--", color="#d46330", label="Exact match")
        ax.set(
            xlabel="Observed wait (min)",
            ylabel="Estimated wait (min)",
            xlim=(0, top),
            ylim=(0, top),
        )
        ax.legend(frameon=False)
        suffix = "linear" if key == "lr" else "rf"
        fig.savefig(PLOTS_DIR / f"actual_vs_predicted_{suffix}.png", dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.1, 5), layout="constrained")
    top_rows = importance[:8][::-1]
    names = [x["feature"].split("__")[-1].replace("_", " ").capitalize() for x in top_rows]
    bars = ax.barh(names, [x["importance"] for x in top_rows], height=0.6, color="#087d80")
    ax.bar_label(bars, labels=[f"{x.get_width():.1%}" for x in bars], padding=5, fontsize=10)
    ax.set_xlim(0, max(x.get_width() for x in bars) * 1.18)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Share of total feature importance")
    fig.savefig(PLOTS_DIR / "feature_importance_rf.png", dpi=150)
    plt.close(fig)


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)
    df = load_data()
    X, y = preprocess_dataframe(df)
    train, test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    ranges = training_ranges(train.assign(timestamp=df.loc[train.index, "timestamp"]))
    print(f"Training on {len(train):,} visits. Evaluating on {len(test):,} held-out visits.")
    predictions, scores = {}, {}
    for key, name in NAMES.items():
        bundle = fit_bundle(key, train, y_train, ranges)
        predictions[key] = bundle.predict(test)
        bundle.metrics = evaluate_model(y_test, predictions[key])
        scores[name] = {"name": name, **bundle.metrics}
        print(name, bundle.metrics)
        joblib.dump(bundle, PATHS[key], compress=3)
        if key == "rf":
            features = bundle.preprocessor.get_feature_names_out()
            importance = sorted(
                [
                    {"feature": str(k), "importance": float(v)}
                    for k, v in zip(features, bundle.model.feature_importances_)
                ],
                key=lambda x: x["importance"],
                reverse=True,
            )
    save_plots(y_test, predictions, importance)
    metrics = {
        "best_model": min(scores, key=lambda name: scores[name]["rmse"]),
        "target": TARGET_COL,
        "rows": len(df),
        "train_rows": len(train),
        "test_rows": len(test),
        "random_state": RANDOM_STATE,
        "features": FEATURES,
        "metrics": scores,
        "top_random_forest_features": importance[:20],
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
