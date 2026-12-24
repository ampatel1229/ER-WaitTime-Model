"""Interactive exploration of synthetic emergency department visits."""

import json
from base64 import b64encode
from datetime import date, datetime, time
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

import train_er_wait_time as er


@st.cache_data
def load_tables(version):
    visits = er.add_engineered_features(er.load_data())
    visits["band"] = er.occupancy_bands(visits.bed_occupancy_rate)
    return visits, pd.read_csv(er.HOSPITALS_CSV)


@st.cache_resource
def read_model(key, version):
    return er.load_model_bundle(key)


def title(text):
    st.html(f'<h2 class="sectionTitle">{escape(text)}</h2>')


def reset():
    # Fresh widget IDs reset the browser controls and Python values together.
    st.session_state.revision = st.session_state.get("revision", 0) + 1


def select_scenario(hospitals):
    with st.container(key="controls"):
        heading, reset_col = st.columns([2.5, 1], vertical_alignment="center")
        with heading:
            title("Scenario inputs")
        reset_col.button(
            "Reset",
            key="reset",
            on_click=reset,
            width="stretch",
            help="Restore defaults for this hospital.",
        )
        name = st.selectbox("Hospital", hospitals.hospital_name, on_change=reset)
        hospital = hospitals.loc[hospitals.hospital_name == name].iloc[0]
        revision = st.session_state.get("revision", 0)
        beds = int(hospital.total_beds)
        st.caption(
            f"{hospital.hospital_size} hospital  ·  {beds} beds  ·  Trauma level {hospital.trauma_level}"
        )
        left, right = st.columns(2)
        day = left.date_input("Visit date", date(2025, 6, 15), key=f"visit_date_{revision}")
        arrival = right.time_input(
            "Arrival time",
            time(14, 30),
            key=f"arrival_time_{revision}",
            help="The model uses the hour of arrival.",
        )
        triage = st.segmented_control(
            "Triage level",
            [1, 2, 3, 4, 5],
            default=3,
            required=True,
            key=f"triage_level_{revision}",
            width="stretch",
        )
        st.caption("1 is the most urgent and 5 is the least urgent in this simulation.")
        left, right = st.columns(2)
        doctors = int(hospital.base_doctors)
        nurses = int(hospital.base_nurses)
        doctors = left.number_input(
            "Doctors on shift", 1, max(20, doctors * 3), doctors, key=f"doctors_on_shift_{revision}"
        )
        nurses = right.number_input(
            "Nurses on shift", 1, max(40, nurses * 3), nurses, key=f"nurses_on_shift_{revision}"
        )
        occupied = st.slider(
            "Occupied beds", 0, beds, round(beds * 0.75), key=f"occupied_beds_{revision}"
        )
        left, right = st.columns(2)
        queue = left.slider("Queue length", 0, 40, 8, key=f"queue_length_{revision}")
        arrivals = right.slider(
            "Arrivals last hour", 0, 40, 5, key=f"patients_arrived_last_hour_{revision}"
        )
        if day is None or arrival is None:
            st.info("Choose a date and arrival time to continue.")
            st.stop()
        return er.row_from_input_dict(
            {
                "hospital_id": hospital.hospital_id,
                "timestamp": datetime.combine(day, arrival),
                "triage_level": triage,
                "doctors_on_shift": doctors,
                "nurses_on_shift": nurses,
                "occupied_beds": occupied,
                "queue_length": queue,
                "patients_arrived_last_hour": arrivals,
            }
        )


def distribution(waits, estimate):
    """Counts in five-minute bins with a continuous marker for the estimate."""
    end = max(60, int(max(waits.max(), estimate) // 60 + 1) * 60)
    counts, _ = np.histogram(waits, bins=np.arange(0, end + 5, 5))
    bars = []
    for i, count in enumerate(counts):
        height = count / counts.max() * 90
        bars.append(
            f'<span style="height:{height:.2f}%" '
            f'title="{i * 5}–{i * 5 + 5} min · {count} visits"></span>'
        )
    position = estimate / end * 100
    return f"""
        <div class="histogram">
        <div class="histHead">Wait distribution · {len(waits):,} visits<span>● Estimate</span></div>
        <div class="distBars" role="img" aria-label="Simulated waits for this hospital in five-minute bins. Estimate {estimate:.1f} minutes.">
          {"".join(bars)}
          <i style="left:{position:.3f}%"></i>
        </div>
        <div class="axis"><span>0 min</span><span>{end // 4}</span><span>{end // 2}</span><span>{3 * end // 4}</span><span>{end} min</span></div>
        </div>"""


def show_result(scenario, visits, models, report):
    data = er.add_engineered_features(scenario)
    row = data.iloc[0]
    warnings = er.range_warnings(row, models["lr"].training_ranges)
    estimates = {key: float(model.predict(data)[0]) for key, model in models.items()}
    waits = visits.loc[visits.hospital_id == row.hospital_id, er.TARGET_COL]
    result_slot = st.empty()
    if warnings:
        st.warning(
            "Outside this hospital’s training range. Treat this as an extrapolation.\n\n"
            + "\n".join(f"- {w}" for w in warnings)
        )
    with st.container(key="models"):
        title("Compare models")
        best = next(k for k, v in er.NAMES.items() if v == report["best_model"])
        selected = st.segmented_control(
            "Prediction model",
            list(models),
            required=True,
            default=best,
            key="model",
            format_func=er.NAMES.get,
            width="stretch",
            label_visibility="collapsed",
        )
        # Keep the selector labels stable when the predictions change.
        st.html(
            '<div class="estimates">'
            + "".join(f"<span>{estimates[k]:.1f} min</span>" for k in models)
            + "</div>"
        )
        mae = models[selected].metrics["mae"]
        st.caption(
            f"Mean absolute error for {er.NAMES[selected]} was {mae:.1f} minutes "
            f"across {report['test_rows']:,} test visits."
        )
    value = estimates[selected]
    diff = value - waits.median()
    direction = "below" if diff < 0 else "above"
    note = (
        f"<b>{abs(diff):.1f} min {direction}</b> the hospital median of {waits.median():.1f} min"
        if abs(diff) >= 0.05
        else "Matches this hospital’s median wait"
    )
    if row.occupied_beds + row.queue_length == 0:
        note = "Simulation rule · No occupied beds or queued patients means zero queue time."
    elif value == 0:
        note = "The model output reached the zero-minute floor."
    result_slot.html(f"""
        <section class="result" aria-label="Prediction">
          <div class="resultTop"><span class="eyebrow">Estimated wait</span><small>{er.NAMES[selected]}</small></div>
          <div class="estimate" aria-live="polite">{value:.1f} <span>min</span></div>
          <div class="compare">{note}</div>
          {distribution(waits, value)}
          <div class="scenarioStats">
            <div><span>Bed occupancy</span><b>{row.bed_occupancy_rate:.0%}</b></div>
            <div><span>Open beds</span><b>{row.total_beds - row.occupied_beds}</b></div>
            <div><span>Patients / staff</span><b>{row.patients_per_staff:.2f}</b></div>
          </div>
        </section>""")
    dt = pd.Timestamp(row.timestamp)
    st.caption(
        f"{dt.day_name()} · {dt.strftime('%H:%M')} · "
        f"{'Weekend' if row.is_weekend else 'Weekday'} · "
        f"{'Flu season' if row.is_flu_season else 'Outside flu season'}"
    )


def visit_patterns(visits):
    waits = visits[er.TARGET_COL]
    stats = [
        ("Simulated visits", f"{len(visits):,}"),
        ("Hospitals", visits.hospital_id.nunique()),
        ("Mean wait", f"{waits.mean():.1f} min"),
        ("Median wait", f"{waits.median():.1f} min"),
    ]
    st.html(
        '<div class="summaryRow">'
        + "".join(
            f'<div class="stat"><small>{name}</small><strong>{val}</strong></div>'
            for name, val in stats
        )
        + "</div>"
    )
    left, right = st.columns(2)
    for col, key, heading, field in [
        (left, "triageChart", "Average wait by triage level", "triage_level"),
        (right, "bedChart", "Average wait by occupancy", "band"),
    ]:
        with col, st.container(key=key):
            title(heading)
            groups = visits.groupby(field, observed=True)[er.TARGET_COL].agg(["mean", "size"])
            rows = []
            for label, group in groups.iterrows():
                name = f"Level {label}" if field == "triage_level" else label
                score = group["mean"]
                rows.append(
                    f'<div class="barRow" title="{int(group["size"]):,} visits"><span>{name}</span>'
                    f'<div><i style="width:{100 * score / waits.max():.2f}%"></i></div>'
                    f"<strong>{score:.1f} min</strong></div>"
                )
            st.html("".join(rows))
    st.caption(
        f"Across all hospitals, the middle half of recorded waits ran from {waits.quantile(0.25):.1f} "
        f"to {waits.quantile(0.75):.1f} minutes. The average queue held {visits.queue_length.mean():.1f} people. "
        "The charts describe associations in simulated data."
    )


def performance(report):
    with st.container(key="report"):
        title("Holdout results")
        st.caption(
            f"{report['train_rows']:,} training visits · {report['test_rows']:,} test visits · "
            f"Random split with seed {report['random_state']}"
        )
        rows = []
        for name, metrics in report["metrics"].items():
            cls = "best" if name == report["best_model"] else ""
            rows.append(
                f'<tr class="{cls}"><td>{escape(name)}</td><td>{metrics["mae"]:.2f}</td>'
                f"<td>{metrics['rmse']:.2f}</td><td>{metrics['r2']:.3f}</td></tr>"
            )
        st.html(
            '<table class="report"><thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th></tr></thead>'
            + "<tbody>"
            + "".join(rows)
            + "</tbody></table>"
        )
        st.caption(
            "The highlighted model has the lowest root mean squared error (RMSE). "
            "Mean absolute error (MAE) and RMSE are in minutes. Lower is better for both. "
            "R² measures the share of variation explained."
        )
    with st.container(key="figures"):
        left, right = st.columns(2)
        with left:
            title("Observed vs. estimated")
            choice = st.radio(
                "Scatter plot model",
                list(er.NAMES.values()),
                horizontal=True,
                label_visibility="collapsed",
            )
            suffix = "linear" if choice == er.NAMES["lr"] else "rf"
            st.image(str(er.PLOTS_DIR / f"actual_vs_predicted_{suffix}.png"), width="stretch")
        with right:
            title("Random Forest feature importance")
            st.caption("The eight largest contributions to splitting decisions across the trees.")
            st.image(str(er.PLOTS_DIR / "feature_importance_rf.png"), width="stretch")
    st.caption(
        "Both models use the same split and the same zero-minute floor as the simulator. "
        "Scores describe simulated visits at the six known hospitals. They do not establish clinical accuracy."
    )


def main():
    st.set_page_config(page_title="ER wait time simulator", page_icon="⏱", layout="wide")
    st.html(er.SCRIPT_DIR / "dashboard.css")
    icon = b64encode((er.SCRIPT_DIR / "pulse.svg").read_bytes()).decode("ascii")
    st.html(f"""
        <header class="mast">
        <img alt="" src="data:image/svg+xml;base64,{icon}">
        <div><h1>ER wait time simulator</h1><p>Explore how staffing, capacity and demand affect simulated waits.</p></div>
        <span class="simTag">Simulated data</span></header>""")
    files = [er.VISITS_CSV, er.HOSPITALS_CSV]
    if not all(path.exists() for path in files):
        st.error("Restore er_wait_times.csv and hospitals_reference.csv in the project folder.")
        st.stop()
    outputs = [
        er.METRICS_PATH,
        *er.PATHS.values(),
        *(
            er.PLOTS_DIR / p
            for p in (
                "actual_vs_predicted_linear.png",
                "actual_vs_predicted_rf.png",
                "feature_importance_rf.png",
            )
        ),
    ]
    if not all(path.exists() for path in outputs):
        st.info("Train the models once from the project folder, then refresh the page.")
        st.code("python train_er_wait_time.py", language="bash")
        st.stop()
    try:
        visits, hospitals = load_tables(tuple(p.stat().st_mtime_ns for p in files))
        report = json.loads(er.METRICS_PATH.read_text(encoding="utf-8"))
        models = {k: read_model(k, path.stat().st_mtime_ns) for k, path in er.PATHS.items()}
    except (ValueError, OSError, EOFError) as exc:
        st.error(f"Unable to load the simulation. {exc}")
        st.stop()
    simulator, insights, results = st.tabs(["Simulator", "Visit patterns", "Model performance"])
    with simulator:
        left, right = st.columns([1, 1.12], gap="medium")
        with left:
            scenario = select_scenario(hospitals)
        with right:
            show_result(scenario, visits, models, report)
    with insights:
        visit_patterns(visits)
    with results:
        performance(report)
    st.html(
        '<div class="foot"><span>Educational simulation only. Do not use for clinical decisions.</span>'
        "<span>Aman Patel</span></div>"
    )


if __name__ == "__main__":
    main()
