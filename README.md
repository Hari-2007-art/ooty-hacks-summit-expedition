# FIRELINE — Autonomous Wildfire Simulation & Containment Intelligence

**Ooty Hacks 2026 | The Summit Expedition | Mission 01 — The Fireline**

FIRELINE is a software-based wildfire simulation and containment decision-support prototype. It models wildfire propagation across a spatial grid, evaluates environmental risk factors, and compares firefighting containment strategies through an interactive Streamlit dashboard.

## Problem Statement

Wildfire propagation is influenced by environmental conditions such as terrain, vegetation, moisture, temperature, and wind. Efficient containment requires understanding potential fire spread and allocating limited firefighting resources effectively.

FIRELINE aims to provide an interactive platform for simulating wildfire scenarios and evaluating containment strategies.

## Our Solution

1. **Environmental data processing:** Import and prepare environmental datasets for simulation.
2. **Risk assessment:** Calculate environmental risk using vegetation, moisture, slope, temperature, wind, and humidity.
3. **Fire simulation:** Model fire propagation using a stochastic neighbourhood-based simulation.
4. **Containment strategies:** Compare baseline and optimised firefighting allocation strategies.
5. **Performance evaluation:** Compare simulation metrics under identical initial conditions.
6. **Visualisation:** Display terrain, fire propagation, environmental risk, and firefighting units through an interactive dashboard.

## Key Features

- 64 × 64 simulation grid.
- 100-metre cell convention.
- 10-minute simulation time steps.
- Environmental wildfire risk assessment.
- Physics-inspired stochastic fire propagation.
- Multiple simulated firefighting agents.
- Baseline versus optimised strategy comparison.
- Interactive 3D terrain and fire visualisation.
- Dataset upload and configurable column mapping.
- Adaption AI integration for data adaptation and analysis.

## Architecture

```text
Environmental Datasets
        |
        v
Data Cleaning and Preprocessing
        |
        v
Environmental Grid Generation
        |
        v
Risk Assessment
        |
        v
Fire Propagation Simulation
        |
        v
Firefighting Strategy Evaluation
        |
        v
Baseline vs Optimised Comparison
        |
        v
Streamlit Dashboard
```

Adaption AI provides an additional data adaptation and analysis workflow.

## Adaption AI Integration

FIRELINE integrates the Adaption AI platform through its Python SDK.

The integration supports:
- Uploading generated prompt/completion wildfire examples.
- Preparing datasets for adaptation.
- Starting adaptation runs.
- Checking adaptation progress and status.
- Retrieving available evaluation information.
- Using the Responses API for wildfire-related analysis.

Cloud operations require internet connectivity, an API key, and available credits.

**Note:** Adaption dataset adaptation is a separate workflow from the local Random Forest wildfire-risk classifier.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| NumPy | Numerical computation |
| pandas | Dataset processing |
| scikit-learn | Random Forest classifier |
| Streamlit | Interactive dashboard |
| Plotly | Interactive visualisation |
| Adaption AI SDK | Dataset adaptation and AI analysis |

## Setup and Run

### Windows

1. Install Python 3.10–3.12 (64-bit).
2. Clone the repository.
3. Open the project directory.
4. Run `run_windows.bat`.

Alternatively, execute:

```powershell
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### Linux/macOS

```bash
chmod +x run_linux_mac.sh
./run_linux_mac.sh
```

## Adaption AI Configuration

Create an API key in Adaption AI and configure it as an environment variable.

PowerShell:

```powershell
$env:ADAPTION_API_KEY="pt_live_your_key"
streamlit run app.py
```

Linux/macOS:

```bash
export