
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

# --------------------------------------------------
# PAGE 4 - ADAPTION AI (LOCAL DEMO MODE)
# --------------------------------------------------

elif page == "Adaption AI":

    st.subheader("Adaption AI — Local Intelligence Mode")

    st.info(
        "Local demo mode is active. This page uses FIRELINE's "
        "existing terrain data and risk engine. No external API "
        "key or cloud credits are required."
    )

    # Calculate current wildfire risk
    risk = np.asarray(risk_map(data, env), dtype=float)
    risk = np.nan_to_num(risk, nan=0.0)

    st.markdown("### 1. Local AI operational analyst")

    prompt = st.text_area(
        "Ask about the current wildfire conditions",
        "Explain the current wildfire risk pattern and "
        "which environmental factors should be monitored.",
        height=90
    )

    if st.button("Analyse wildfire conditions", type="primary"):

        mean_risk = float(np.mean(risk))
        high_risk = int(np.sum(risk >= 0.65))
        total_cells = risk.size
        high_risk_percent = (
            100 * high_risk / max(total_cells, 1)
        )

        st.markdown("#### Local analysis report")

        st.write(
            f"**Your question:** {prompt}"
        )

        st.metric("Average risk score", f"{mean_risk:.3f}")
        st.metric("High-risk grid cells", f"{high_risk:,}")
        st.metric("High-risk area", f"{high_risk_percent:.1f}%")

        st.markdown("#### Environmental conditions")

        st.write(f"Wind speed: {env['wind_speed']} km/h")
        st.write(f"Wind direction: {env['wind_dir']}°")
        st.write(f"Temperature: {env['temperature']} °C")
        st.write(f"Humidity: {env['humidity']}%")

        if mean_risk >= 0.65:
            st.warning(
                "The current simulation indicates elevated grid risk. "
                "Monitor the high-risk cells and changing environmental "
                "conditions in the simulation."
            )
        elif mean_risk >= 0.35:
            st.warning(
                "The current simulation indicates moderate grid risk. "
                "Continue monitoring wind, temperature, humidity "
                "and the fire front."
            )
        else:
            st.success(
                "The current simulation indicates relatively lower "
                "average grid risk. Continue monitoring changing conditions."
            )

        st.caption(
            "This is a local rule-based analysis of simulated data, "
            "not an external generative AI response or an emergency forecast."
        )

    st.divider()

    # --------------------------------------------------
    # 2. PREPARE LOCAL TRAINING DATA
    # --------------------------------------------------

    st.markdown("### 2. Prepare wildfire training data")

    st.write(
        "Generate a structured dataset from FIRELINE's terrain "
        "and environmental risk layers."
    )

    if st.button("Generate local training dataset"):

        try:
            dataset_columns = {}

            for key, value in data.items():

                array = np.asarray(value)

                if (
                    array.shape == risk.shape
                    and np.issubdtype(array.dtype, np.number)
                ):
                    dataset_columns[key] = (
                        np.nan_to_num(array.astype(float)).ravel()
                    )

            dataset_columns["wind_speed"] = np.full(
                risk.size, env["wind_speed"]
            )

            dataset_columns["wind_direction"] = np.full(
                risk.size, env["wind_dir"]
            )

            dataset_columns["temperature"] = np.full(
                risk.size, env["temperature"]
            )

            dataset_columns["humidity"] = np.full(
                risk.size, env["humidity"]
            )

            dataset_columns["risk_score"] = risk.ravel()

            dataset_columns["high_risk"] = (
                risk.ravel() >= 0.65
            ).astype(int)

            training_df = pd.DataFrame(dataset_columns)

            st.session_state.local_adaption_dataset = training_df
            st.session_state.local_adaption_result = None

            st.success("Local training dataset generated successfully.")

        except Exception as e:
            st.error(f"Dataset generation failed: {e}")

    if "local_adaption_dataset" in st.session_state:

        training_df = st.session_state.local_adaption_dataset

        st.markdown("#### Dataset overview")

        c1, c2, c3 = st.columns(3)

        c1.metric("Records", f"{len(training_df):,}")
        c2.metric("Features", str(len(training_df.columns) - 2))
        c3.metric(
            "High-risk records",
            f"{int(training_df['high_risk'].sum()):,}"
        )

        st.dataframe(
            training_df.head(10),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download wildfire training dataset",
            training_df.to_csv(index=False),
            "fireline_local_training_data.csv",
            "text/csv"
        )

    st.divider()

    # --------------------------------------------------
    # 3. LOCAL DATA ADAPTATION
    # --------------------------------------------------

    st.markdown("### 3. Start local dataset adaptation")

    if "local_adaption_dataset" in st.session_state:

        st.write(
            "Normalize the numerical input features and prepare "
            "the dataset for local model training."
        )

        if st.button("Run local dataset adaptation", type="primary"):

            training_df = st.session_state.local_adaption_dataset.copy()

            feature_columns = [
                column
                for column in training_df.select_dtypes(
                    include=[np.number]
                ).columns
                if column not in ["risk_score", "high_risk"]
            ]

            adapted_df = training_df.copy()

            for column in feature_columns:

                mean_value = adapted_df[column].mean()
                std_value = adapted_df[column].std()

                if pd.isna(std_value) or std_value == 0:
                    std_value = 1.0

                adapted_df[column] = (
                    adapted_df[column] - mean_value
                ) / std_value

            st.session_state.local_adapted_dataset = adapted_df
            st.session_state.local_adaption_result = {
                "status": "completed",
                "records": len(adapted_df),
                "features": len(feature_columns)
            }

            st.success("Local dataset adaptation completed.")

        if st.session_state.get("local_adaption_result"):

            result = st.session_state.local_adaption_result

            st.json(result)

            st.download_button(
                "Download adapted dataset",
                st.session_state.local_adapted_dataset.to_csv(
                    index=False
                ),
                "fireline_adapted_dataset.csv",
                "text/csv"
            )

    else:
        st.info(
            "Generate the local training dataset before starting adaptation."
        )

    st.divider()

    # --------------------------------------------------
    # 4. LOCAL MODEL TRAINING AND EVALUATION
    # --------------------------------------------------

    st.markdown("### 4. Train and evaluate the local model")

    st.write(
        "Train FIRELINE's existing Random Forest predictor "
        "and display its holdout proxy-label evaluation."
    )

    if st.button("Train local Random Forest model"):

        try:
            with st.spinner("Training local predictive model..."):

                model, score, features = train_predictor(data, env)

                st.session_state.local_adaption_model_score = score
                st.session_state.local_adaption_model_features = features

            st.success("Local model training completed.")

        except Exception as e:
            st.error(f"Model training failed: {e}")

    if "local_adaption_model_score" in st.session_state:

        st.metric(
            "Holdout proxy-label accuracy",
            f"{st.session_state.local_adaption_model_score:.1%}"
        )

        st.write(
            "**Model features:**",
            ", ".join(
                st.session_state.local_adaption_model_features
            )
        )

        st.caption(
            "This score measures performance against simulated proxy labels. "
            "It is not validated real-world wildfire prediction accuracy."
        )

    st.divider()

    st.caption(
        "FIRELINE Local Demo Mode does not submit cloud jobs, "
        "consume external credits, or claim a live Adaption AI connection."
    )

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
