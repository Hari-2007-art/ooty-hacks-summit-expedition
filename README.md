# FIRELINE — Autonomous Wildfire Simulation & Containment Intelligence

A software-only hackathon prototype for OOTY HACKS 2026 Mission 01.

## Run on Windows
1. Install Python 3.10–3.12 (64-bit).
2. Extract the ZIP.
3. Double-click `run_windows.bat`.
4. Wait for dependencies to install. Streamlit opens the dashboard in your browser.

Or run manually:
```powershell
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Run on Linux/macOS
```bash
chmod +x run_linux_mac.sh
./run_linux_mac.sh
```

## Adaption AI
1. Register using the organizer-provided referral link.
2. Create an API key in Adaption Settings → API keys.
3. Set it as an environment variable before launching.

PowerShell (current terminal):
```powershell
$env:ADAPTION_API_KEY="pt_live_your_key"
streamlit run app.py
```
Linux/macOS:
```bash
export ADAPTION_API_KEY="pt_live_your_key"
streamlit run app.py
```

The Adaption page uses the Responses API for analysis and can upload generated prompt/completion wildfire examples to Adaptive Data. Cloud operations require internet access, an active key, and credits. Do not put a real key in source code or the submission ZIP.

## Dataset compatibility
Upload CSV, XLSX, JSON, or Parquet. Use the column-mapping controls to map elevation, slope, vegetation/fuel, moisture, temperature, wind, coordinates, and optional observed fire/burn indicator. The app removes exact duplicate rows, imputes missing numeric values, normalizes mapped values, and bins coordinate data to a 64×64 grid when coordinates exist. Without coordinates, it maps rows in file order. Always verify units, time fields, and spatial conventions against the organizers' dataset specification.

**Important:** The exact organizer dataset schema has not been provided in the current brief. This is configurable ingestion, not a guarantee that every arbitrary file can be interpreted correctly without mapping.

## What is implemented
- 64×64 grid, 100 m cell convention, 10-minute simulation steps.
- Environmental risk surface using vegetation, moisture, slope, temperature, wind, and humidity.
- Physics-inspired stochastic neighborhood fire spread.
- Local Random Forest predictive classifier trained against synthetic proxy labels when no observed labels are supplied.
- Multiple simulated firefighting agents with finite suppression radius.
- Baseline vs optimized strategy comparison.
- Rotatable 3D Plotly terrain with risk surface, fire cells, and agent markers.
- Adaption Responses API and Adaptive Data integration path.

## Scientific and operational limitations
This is a prototype, not a certified wildfire forecast or emergency response system. The local Random Forest target is a synthetic physics-inspired proxy; its displayed holdout accuracy is not real-world predictive accuracy. The propagation engine is a simplified cellular simulation and should be calibrated/validated against organizer historical data before interpreting metrics. The prototype does not currently implement a full terrain-aware shortest-path planner, detailed water/cooldown accounting, or live satellite ingestion. The optimizer is a heuristic allocation policy.

## Organizer test checklist
- Confirm dataset columns, units, CRS, timestamps, missing-value codes, and grid orientation.
- Map all core environmental layers, including wind direction if present (the current UI uses a scenario-level wind direction).
- Verify that mandatory core simulation data is used rather than only the built-in demo.
- Run both strategies with identical starting conditions.
- Save evaluation metrics and document assumptions.
- Configure and test Adaption API access before judging.
