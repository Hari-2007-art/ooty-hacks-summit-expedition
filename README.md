# FireLine AI: Autonomous Wildfire Simulation and Containment Intelligence

**Ooty Hacks 2026 | The Summit Expedition | Mission 01, The Fireline**

An offline-capable decision-support platform that simulates wildfire spread on a 64 x 64 grid
(100 m cells, 10-minute steps), predicts where fire will go, and coordinates a limited fleet of
firefighting units to contain it. Every run compares a **baseline** strategy against an
**optimised** strategy under identical initial conditions.

## Team
| Name | Role |
|------|------|
| Hari | [fill in] |
| [Teammate 2] | [fill in] |
| [Teammate 3] | [fill in] |
| [Teammate 4] | [fill in] |

## Problem Statement
Wildfire spread depends on terrain, vegetation, moisture, wind and weather. Build a platform that
models and predicts propagation, coordinates multiple firefighting units under movement, capacity
and cooldown constraints, optimises scarce resources, visualises everything interactively, and
proves measurable improvement over a baseline.

## Our Solution
1. **Clean and integrate** the multi-source datasets into one spatial-temporal grid.
2. **Predict** ignition probability and vulnerable cells with a lightweight gradient-boosted model.
3. **Simulate** fire spread with a physics-informed cellular automaton (slope, wind, fuel, moisture).
4. **Coordinate** firefighting units with a risk-aware assignment optimiser that targets the
   predicted fire front, replanned every step.
5. **Evaluate** baseline vs optimised over many seeded runs: burned area, containment time,
   resource use, travel distance.
6. **Visualise** side by side in an interactive Streamlit app.

### What makes it different
- Prediction feeds the optimiser: units are sent where fire **will be**, not where it is.
- Monte Carlo ensembles give an uncertainty-aware risk map.
- Replans when wind or weather changes (adaptability criterion).
- Adaption AI is used to fix and augment the training data, with a measured model improvement.

## Architecture
```
Raw datasets -> Cleaning + Feature engineering -> Adaption AI (augment / balance)
                                |                            |
                                v                            v
                       Core grid state  <-----  Predictive model (risk map)
                                |                            |
                                v                            v
                 Physics-informed fire simulator  ->  Multi-agent optimiser
                                |                            |
                                +-----------> Evaluation (baseline vs optimised)
                                                             |
                                                     Streamlit dashboard
```
The core simulation runs fully **offline**. Adaption is used in the data pipeline and its output is
saved in the repo.

## Use of Adaption AI
| Step | What we did | Result |
|------|-------------|--------|
| Dataset optimisation | [fill in] | [fill in] |
| Augmentation / synthetic data | [fill in] | [fill in] |
| Model evaluation | Trained on original vs adapted data | [fill in metrics] |

## Results
| Metric | Baseline | Optimised | Improvement |
|--------|----------|-----------|-------------|
| Total burned area (cells) | [ ] | [ ] | [ ]% |
| Containment time (steps) | [ ] | [ ] | [ ]% |
| Resource consumption | [ ] | [ ] | [ ]% |
| Total unit travel distance | [ ] | [ ] | [ ]% |
(Averaged over [N] seeded runs with identical initial conditions.)

## Tech Stack
Python, NumPy, pandas, scikit-learn / LightGBM, SciPy, Streamlit, Plotly/Matplotlib, Adaption SDK.

## Open-Source Libraries, Datasets and Pretrained Models (disclosure)
| Name | Type | Source |
|------|------|--------|
| NumPy, pandas, SciPy | Library | PyPI |
| scikit-learn / LightGBM | Library | PyPI |
| Streamlit, Plotly | Library | PyPI |
| Adaption AI | Platform / SDK | adaptionlabs.ai |
| Organiser-provided datasets | Dataset | Ooty Hacks 2026 |
| [supplementary dataset] | Dataset | [link] |

## Setup and Run
```
git clone https://github.com/Hari-2007-art/ooty-hacks-summit-expedition.git
cd ooty-hacks-summit-expedition
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python backend/run_pipeline.py      # preprocess + train
streamlit run frontend/app.py       # launch dashboard
```

## Folder Structure
```
/backend    preprocessing, model, simulator, agents, evaluation
/frontend   Streamlit app
/data       raw + processed datasets (large files not committed)
/docs       slides, demo video, diagrams
```

## Assumptions and Limitations
- [Fire spread uses a simplified physics-informed model, not full Rothermel.]
- [Units are modelled as ... ]
- [fill in]

## Future Scope
- Real-time weather feed integration (optional, online mode)
- Drone units and water-source logistics
- Calibration against real Nilgiris burn records
