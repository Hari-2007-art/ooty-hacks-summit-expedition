
import os
import json
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from fireline.data import load_and_grid, demo_grid, make_training_examples
from fireline.engine import train_predictor, simulate, compare_runs, risk_map
from fireline.adaption import (
    adaption_status,
    ask_adaption,
    prepare_adaption_data,
    start_adaption_run,
    check_adaption_status,
    get_adaption_evaluation
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FIRELINE | Wildfire Intelligence",
    page_icon="🔥",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: radial-gradient(
        circle at 15% 0%,
        #17212b 0,
        #0b1118 42%,
        #080d12 100%
    );
    color: #e8eef4;
}

section[data-testid="stSidebar"] {
    background: #101922;
}

div[data-testid="stMetric"] {
    background: #111d27;
    border: 1px solid #263847;
    padding: 12px;
    border-radius: 12px;
}

h1, h2, h3 {
    letter-spacing: .04em;
}

.smallmuted {
    color: #8fa5b6;
    font-size: 12px;
}

div.stButton>button {
    border-radius: 8px;
    border: 1px solid #365166;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------

if "grid_data" not in st.session_state:
    st.session_state.grid_data = demo_grid()

if "simulation" not in st.session_state:
    st.session_state.simulation = None

if "source_name" not in st.session_state:
    st.session_state.source_name = "Built-in demonstration scenario"

if "adaption_dataset_id" not in st.session_state:
    # Existing adaptation run submitted successfully.
    st.session_state.adaption_dataset_id = (
        "c5eafd6b-3ac2-460c-9040-70fb5ca0ac17"
    )

# Recover from the earlier prepared dataset ID.
elif st.session_state.adaption_dataset_id == (
    "bce34f26-4c55-40d2-b20d-f8d762e3234e"
):
    st.session_state.adaption_dataset_id = (
        "c5eafd6b-3ac2-460c-9040-70fb5ca0ac17"
    )

if "adaption_run_result" not in st.session_state:
    st.session_state.adaption_run_result = None

if "adaption_status_result" not in st.session_state:
    st.session_state.adaption_status_result = None

if "adaption_evaluation_result" not in st.session_state:
    st.session_state.adaption_evaluation_result = None


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🔥 FIRELINE")

st.caption(
    "AUTONOMOUS WILDFIRE SIMULATION & CONTAINMENT INTELLIGENCE"
)

st.markdown(
    "**MISSION 01 — THE FIRELINE**  ·  "
    "64 × 64 grid  ·  "
    "100 m cells  ·  "
    "10-minute simulation steps"
)


# --------------------------------------------------
# SIDEBAR - MISSION CONTROL
# --------------------------------------------------

with st.sidebar:

    st.header("MISSION CONTROL")

    page = st.radio(
        "Navigation",
        [
            "Live Operations",
            "Dataset & AI Lab",
            "Strategy Evaluation",
            "Adaption AI",
            "About & Submission"
        ]
    )

    st.divider()

    st.markdown("**Simulation parameters**")

    wind_speed = st.slider(
        "Wind speed (km/h)",
        0,
        60,
        22
    )

    wind_dir = st.slider(
        "Wind direction (degrees)",
        0,
        359,
        45
    )

    temperature = st.slider(
        "Temperature (°C)",
        10,
        48,
        34
    )

    humidity = st.slider(
        "Relative humidity (%)",
        5,
        100,
        28
    )

    st.caption(
        "Direction is the direction the wind is blowing towards."
    )

    st.divider()

    st.markdown("**Data source**")

    st.caption(st.session_state.source_name)

    if st.button("Reset to demo data", use_container_width=True):

        st.session_state.grid_data = demo_grid()

        st.session_state.source_name = (
            "Built-in demonstration scenario"
        )

        st.session_state.simulation = None

        st.rerun()


# --------------------------------------------------
# GLOBAL DATA
# --------------------------------------------------

data = st.session_state.grid_data

env = {
    "wind_speed": wind_speed,
    "wind_dir": wind_dir,
    "temperature": temperature,
    "humidity": humidity
}


def metric_row(metrics):

    cols = st.columns(4)

    for c, (label, val, delta) in zip(cols, metrics):
        c.metric(label, val, delta)


# --------------------------------------------------
# PAGE 1 - LIVE OPERATIONS
# --------------------------------------------------

if page == "Live Operations":

    st.subheader("Operational picture")

    st.markdown(
        '<span class="smallmuted">'
        'ROTATABLE 3D TERRAIN · FIRE FRONT · '
        'AGENT TRACKING · RISK INTELLIGENCE'
        '</span>',
        unsafe_allow_html=True
    )

    risk = risk_map(data, env)

    if st.session_state.simulation is None:

        sim = simulate(
            data,
            env,
            strategy="optimized",
            steps=18
        )

        st.session_state.simulation = sim

    sim = st.session_state.simulation

    frame_idx = st.slider(
        "Simulation timeline · 10 minutes per step",
        0,
        len(sim["frames"]) - 1,
        min(5, len(sim["frames"]) - 1)
    )

    frame = sim["frames"][frame_idx]

    c1, c2 = st.columns([1.55, 1])

    with c1:

        yy, xx = np.mgrid[0:64, 0:64]

        z = data["elevation"]

        fire = frame["fire"]

        fig = go.Figure()

        fig.add_trace(
            go.Surface(
                x=xx,
                y=yy,
                z=z,
                surfacecolor=risk,
                colorscale=[
                    [0, "#132b36"],
                    [.35, "#d6a52c"],
                    [.65, "#f06b28"],
                    [1, "#d72626"]
                ],
                cmin=0,
                cmax=1,
                opacity=.94,
                colorbar=dict(
                    title="Risk",
                    thickness=12
                )
            )
        )

        fy, fx = np.where(fire > 0)

        if len(fx):

            fig.add_trace(
                go.Scatter3d(
                    x=fx,
                    y=fy,
                    z=z[fy, fx] + 5,
                    mode="markers",
                    marker=dict(
                        size=3,
                        color="#ff321f"
                    ),
                    name="Active fire"
                )
            )

        for i, (ay, ax) in enumerate(frame["agents"]):

            fig.add_trace(
                go.Scatter3d(
                    x=[ax],
                    y=[ay],
                    z=[z[ay, ax] + 8],
                    mode="markers+text",
                    text=[f"U{i+1}"],
                    textposition="top center",
                    marker=dict(
                        size=7,
                        color="#3dd6d0",
                        symbol="diamond"
                    ),
                    name=f"Unit {i+1}"
                )
            )

        fig.update_layout(
            height=590,
            margin=dict(l=0, r=0, t=5, b=0),
            paper_bgcolor="#0b1118",
            plot_bgcolor="#0b1118",
            font_color="#dbe7ef",
            scene=dict(
                bgcolor="#0b1118",
                xaxis_title="Grid X",
                yaxis_title="Grid Y",
                zaxis_title="Elevation (m)",
                aspectmode="manual",
                aspectratio=dict(
                    x=1,
                    y=1,
                    z=.28
                ),
                camera=dict(
                    eye=dict(
                        x=1.5,
                        y=1.5,
                        z=1.1
                    )
                )
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={
                "scrollZoom": True,
                "displaylogo": False
            }
        )

        st.caption(
            "Drag to rotate 360°. Scroll to zoom. "
            "This is a simulated terrain surface, not live satellite imagery."
        )

    with c2:

        st.markdown("#### LIVE TELEMETRY")

        metric_row([
            ("SIM TIME", f"{frame_idx * 10} min", None),
            ("ACTIVE CELLS", f"{int(frame['fire'].sum()):,}", None),
            ("UNITS DEPLOYED", str(len(frame["agents"])), None),
            ("RISK CELLS", f"{int((risk > .65).sum()):,}", None)
        ])

        st.markdown("#### ENVIRONMENT")

        st.write(f"Wind: **{wind_speed} km/h** · {wind_dir}°")

        st.write(f"Temperature: **{temperature} °C**")

        st.write(f"Humidity: **{humidity}%**")

        st.markdown("#### UNIT STATUS")

        for i, (ay, ax) in enumerate(frame["agents"]):

            st.write(
                f"🟦 Unit {i+1} — grid ({ax}, {ay}) · operational"
            )

        st.markdown("#### CURRENT ALERT")

        st.warning(
            "Prioritize high-risk cells downwind of the active fire front. "
            "Outputs are decision-support simulations, not emergency instructions."
        )

        if st.button(
            "Run optimized simulation again",
            type="primary",
            use_container_width=True
        ):

            st.session_state.simulation = simulate(
                data,
                env,
                "optimized",
                18
            )

            st.rerun()


# --------------------------------------------------
# PAGE 2 - DATASET & AI LAB
# --------------------------------------------------

elif page == "Dataset & AI Lab":

    st.subheader("Dataset ingestion & preprocessing")

    st.write(
        "Upload organizer datasets. The ingestion layer accepts CSV, "
        "Excel, JSON, and Parquet; maps environmental fields into the "
        "required 64 × 64 grid; removes duplicate rows; imputes missing "
        "numeric values; and reports the transformations."
    )

    upload = st.file_uploader(
        "Upload wildfire dataset",
        type=["csv", "xlsx", "xls", "json", "parquet"]
    )

    if upload is not None:

        try:

            if upload.name.endswith(".csv"):
                raw = pd.read_csv(upload)

            elif upload.name.endswith((".xlsx", ".xls")):
                raw = pd.read_excel(upload)

            elif upload.name.endswith(".json"):
                raw = pd.read_json(upload)

            else:
                raw = pd.read_parquet(upload)

            st.write(
                f"Loaded **{len(raw):,} rows** × "
                f"**{len(raw.columns)} columns**"
            )

            st.dataframe(
                raw.head(12),
                use_container_width=True
            )

            st.markdown("**Map your dataset columns**")

            cols = list(raw.columns)

            def choose(label, guesses):

                default = next(
                    (
                        cols.index(c)
                        for c in cols
                        if any(
                            g in str(c).lower()
                            for g in guesses
                        )
                    ),
                    0
                )

                return st.selectbox(
                    label,
                    ["(not available)"] + cols,
                    index=(default + 1 if cols else 0),
                    key=label
                )

            mapping = {

                "elevation": choose(
                    "Elevation column",
                    ["elev", "altitude", "height"]
                ),

                "slope": choose(
                    "Slope column",
                    ["slope", "gradient"]
                ),

                "vegetation": choose(
                    "Vegetation / fuel column",
                    ["veget", "fuel", "ndvi", "landcover"]
                ),

                "moisture": choose(
                    "Fuel / soil moisture column",
                    ["moist", "humidity", "fuel_moist"]
                ),

                "temperature": choose(
                    "Temperature column",
                    ["temp"]
                ),

                "wind": choose(
                    "Wind speed column",
                    ["wind_speed", "windspeed"]
                ),

                "latitude": choose(
                    "Latitude column",
                    ["latitude", "lat"]
                ),

                "longitude": choose(
                    "Longitude column",
                    ["longitude", "lon", "lng"]
                ),

                "fire": choose(
                    "Observed fire / burned indicator (optional)",
                    ["burn", "fire", "ignition", "active"]
                )
            }

            if st.button(
                "Preprocess and load 64×64 grid",
                type="primary"
            ):

                grid, report = load_and_grid(raw, mapping)

                st.session_state.grid_data = grid

                st.session_state.source_name = upload.name

                st.session_state.simulation = None

                st.session_state.preprocess_report = report

                st.success(
                    "Dataset converted to the required simulation grid."
                )

                st.rerun()

        except Exception as e:

            st.error(f"Could not read this file: {e}")

    if "preprocess_report" in st.session_state:

        st.markdown("#### Preprocessing report")

        st.json(st.session_state.preprocess_report)

    st.divider()

    st.markdown("#### Predictive model")

    st.write(
        "A local Random Forest classifier is trained against a transparent "
        "physics-inspired proxy label built from environmental conditions. "
        "When organizer-provided historical ignition/burn labels are mapped, "
        "use those for supervised validation rather than treating proxy "
        "performance as ground truth."
    )

    if st.button("Train / refresh local predictive model"):

        model, score, features = train_predictor(data, env)

        st.session_state.model_score = score

        st.session_state.model_features = features

        st.success(
            f"Local model trained. Holdout proxy-label accuracy: {score:.3f}"
        )

    if "model_score" in st.session_state:

        st.metric(
            "Holdout accuracy (proxy labels)",
            f"{st.session_state.model_score:.1%}"
        )

        st.caption(
            "This is not a measured real-world wildfire forecasting accuracy."
        )

        st.write(
            "Features:",
            ", ".join(st.session_state.model_features)
        )


# --------------------------------------------------
# PAGE 3 - STRATEGY EVALUATION
# --------------------------------------------------

elif page == "Strategy Evaluation":

    st.subheader("Baseline vs AI-assisted containment")

    st.write(
        "Both strategies use the same terrain, weather, ignition point, "
        "grid resolution, and simulation duration. Baseline units respond "
        "to the nearest active fire. Optimized units prioritize high-risk "
        "downwind cells."
    )

    steps = st.slider(
        "Evaluation duration (10-minute steps)",
        8,
        36,
        24
    )

    units = st.slider(
        "Available firefighting units",
        1,
        8,
        4
    )

    if st.button(
        "Run controlled comparison",
        type="primary"
    ):

        base = simulate(
            data,
            env,
            "baseline",
            steps,
            units
        )

        opt = simulate(
            data,
            env,
            "optimized",
            steps,
            units
        )

        st.session_state.comparison = compare_runs(
            base,
            opt
        )

    if "comparison" in st.session_state:

        comp = st.session_state.comparison

        df = pd.DataFrame(comp["rows"])

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        a, b = st.columns(2)

        a.metric(
            "Burned area reduction",
            f"{comp['burn_reduction']:.1f}%"
        )

        b.metric(
            "Resource-use reduction",
            f"{comp['resource_reduction']:.1f}%"
        )

        fig = px.bar(
            df,
            x="Metric",
            y="Value",
            color="Strategy",
            barmode="group",
            template="plotly_dark",
            title="Scenario metrics"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.caption(
            "Simulation-derived comparative indicators. "
            "They are not field-validated operational outcomes."
        )

        st.download_button(
            "Download evaluation report (CSV)",
            df.to_csv(index=False),
            "fireline_evaluation.csv",
            "text/csv"
        )


# --------------------------------------------------
# PAGE 4 - ADAPTION AI
# --------------------------------------------------

elif page == "Adaption AI":

    st.subheader("Adaption AI integration")

    st.write(
        "Adaption AI provides cloud-based data adaptation and "
        "AI-assisted operational analysis. The core FIRELINE "
        "simulation continues to run locally."
    )

    status = adaption_status()

    st.info(status)

    st.divider()

    # 1. AI operational analyst

    st.markdown("#### 1. AI operational analyst")

    prompt = st.text_area(
        "Question for Adaption AI",
        "Explain the current wildfire risk pattern and "
        "recommend which factors the response team should monitor.",
        height=90
    )

    if st.button(
        "Ask Adaption AI",
        type="primary"
    ):

        with st.spinner("Requesting Adaption inference..."):

            result = ask_adaption(
                prompt,
                data,
                env,
                st.session_state.simulation
            )

        st.markdown(result)

    st.divider()

    # 2. Prepare dataset and estimate credits

    st.markdown("#### 2. Prepare wildfire training data")

    st.write(
        "Generate synthetic environmental risk examples, "
        "upload them to Adaption, and estimate the adaptation cost."
    )

    if st.button("Prepare dataset and estimate credits"):

        with st.spinner("Preparing and uploading dataset..."):

            result = prepare_adaption_data(data, env)

        st.json(result)

        if result.get("status") == "estimated":

            st.session_state.adaption_dataset_id = result["dataset_id"]

            st.session_state.adaption_run_result = None

            st.session_state.adaption_status_result = None

            st.session_state.adaption_evaluation_result = None

            st.success(
                "Dataset prepared and credit estimate received."
            )

    st.divider()

    # 3. Start actual adaptation

    st.markdown("#### 3. Start dataset adaptation")

    dataset_id = st.session_state.adaption_dataset_id

    if dataset_id:

        st.write("Current dataset ID:")

        st.code(dataset_id)

        st.warning(
            "Starting adaptation may consume Adaption AI credits. "
            "Review the estimate before proceeding."
        )

        # Do not submit the already-started run a second time.
        run_already_submitted = (
            st.session_state.adaption_run_result is not None
            and st.session_state.adaption_run_result.get("status") == "submitted"
        )

        if run_already_submitted:

            st.success(
                "An adaptation request has already been submitted."
            )

        else:

            if st.button("Start actual adaptation run"):

                with st.spinner("Submitting adaptation request..."):

                    result = start_adaption_run(dataset_id)

                st.session_state.adaption_run_result = result

                st.json(result)

                if result.get("status") == "submitted":

                    st.session_state.adaption_dataset_id = (
                        result.get("dataset_id") or dataset_id
                    )

                    st.session_state.adaption_status_result = None

                    st.session_state.adaption_evaluation_result = None

                    st.success(
                        "Adaptation request submitted."
                    )

    else:

        st.info(
            "Prepare a dataset and estimate credits before starting adaptation."
        )

    st.divider()

    # 4. Check adaptation status

    st.markdown("#### 4. Check adaptation progress")

    dataset_id = st.session_state.adaption_dataset_id

    if dataset_id:

        if st.button("Check Adaption status"):

            with st.spinner("Checking dataset status..."):

                result = check_adaption_status(dataset_id)

            st.session_state.adaption_status_result = result

        if st.session_state.adaption_status_result:

            current_status = st.session_state.adaption_status_result

            st.json(current_status)

            status_value = current_status.get("status")

            if status_value == "succeeded":

                st.success(
                    "Dataset adaptation completed."
                )

                if st.button("View adaptation evaluation"):

                    with st.spinner("Retrieving evaluation..."):

                        evaluation = get_adaption_evaluation(
                            dataset_id
                        )

                    st.session_state.adaption_evaluation_result = evaluation

            elif status_value == "failed":

                st.error(
                    "Adaptation failed. Review the error details above."
                )

            elif status_value == "running":

                st.info(
                    "Adaptation is currently running."
                )

            elif status_value == "pending":

                st.info(
                    "Adaptation is pending."
                )

            elif status_value == "awaiting_input":

                st.warning(
                    "The dataset is waiting for an adaptation request."
                )

        if st.session_state.adaption_evaluation_result:

            st.markdown("#### Adaptation evaluation")

            st.json(
                st.session_state.adaption_evaluation_result
            )

    else:

        st.info(
            "No Adaption dataset is currently selected."
        )

    st.caption(
        "Adaption cloud operations require internet access and may consume "
        "credits. Synthetic proxy-risk examples are not real wildfire "
        "observations or validated future-spread predictions."
    )


# --------------------------------------------------
# PAGE 5 - ABOUT & SUBMISSION
# --------------------------------------------------

elif page == "About & Submission":

    st.subheader("System architecture & submission notes")

    st.markdown("""
    **Pipeline:**

    Dataset ingestion → cleaning / feature engineering → 64×64 spatial grid
    → local predictive model → physics-inspired propagation
    → multi-agent allocation → baseline/optimized evaluation
    → interactive visualization.

    **Core assumptions:**

    100 m cells; 10-minute time step; simplified neighborhood spread;
    wind and slope influence spread probability; moisture and humidity
    suppress spread; agents move one grid cell per time step and have
    a finite suppression radius.

    **Limitations:**

    This is a hackathon decision-support prototype. It is not a certified
    wildfire forecast, does not ingest live satellite feeds, and must not
    be used for real emergency response. The exact organizer dataset schema
    is not yet available, so column mapping is configurable rather than
    hard-coded.
    """)

    st.download_button(
        "Download current grid as CSV",
        pd.DataFrame({
            k: v.ravel()
            for k, v in data.items()
        }).to_csv(index=False),
        "fireline_grid.csv",
        "text/csv"
    )

    st.markdown("**Organizer test checklist**")

    st.markdown("""
    - [ ] Load organizer core simulation dataset
    - [ ] Confirm all mandatory environmental layers mapped
    - [ ] Confirm grid dimensions are 64 × 64
    - [ ] Run identical baseline and optimized scenarios
    - [ ] Record burned area, containment time, resources, and travel distance
    - [ ] Configure Adaption API key and test live integration
    """)

    st.warning(
        "Before portal submission, test this project with the organizers' "
        "actual dataset specification. No application can guarantee "
        "compatibility with an unseen schema."
    )
