# PROJECT CONTEXT (paste this into a new Claude chat to continue)

## Event
- Ooty Hacks 2026: The Summit Expedition (HackHere), 24-hour offline national hackathon, Ooty
- Dates: Dec 19-20, 2026. PS received Dec 19 ~17:05 IST (treat as Hour 0 unless told otherwise)
- Team size 1-4 | Windows, CMD, VS Code
- Repo: https://github.com/Hari-2007-art/ooty-hacks-summit-expedition

## ASSIGNED: Mission 01, The Fireline
Autonomous Wildfire Simulation and Containment Intelligence.
Required: data preprocessing and integration, predictive model (ignition probability, propagation,
vulnerable regions), physics-based fire simulation, multi-agent firefighting coordination
(movement limits, capacity, cooldown), resource optimisation, interactive visualisation,
baseline vs optimised comparison under identical initial conditions.

## Constraints from PS
- 64 x 64 grid, 100 m per cell, 10-minute simulation step
- Limited firefighting resources
- Core simulation datasets mandatory; supplementary historical datasets optional
- Core simulation must run WITHOUT continuous internet
- Software-only solution
- Data is messy: missing values, duplicates, inconsistent units, mixed formats

## Evaluation criteria
Data quality/preprocessing; predictive model performance and validation; simulation accuracy and
consistency; resource allocation efficiency; burned area and containment time; resource use and
travel distance; adaptability to changing conditions; functional implementation and understanding.
Bonus: surprise challenge at Hour 12 (optional).

## Deliverables
Working platform, reproducible pipeline, interactive UI, quantitative baseline vs optimised
comparison, source code + documentation of methods, assumptions, limitations.

## MANDATORY: Adaption AI
- Must be meaningfully integrated; counted in evaluation. 1,250 credits per participant.
- Register ONLY through the organisers' referral link (not the website directly), each member
  individually. Use the same email you will log in with.
- Features: dataset optimisation/augmentation, synthetic data, model training/fine-tuning, evaluation.
- Python SDK: `pip install adaption`; API key from app Settings -> API keys; docs.adaptionlabs.ai
  (verify exact usage there). Datasets API: create dataset, run (augment), status, evaluation, download.
- Our use: upload messy/imbalanced supplementary wildfire dataset -> adapt/augment -> download ->
  train predictive model on original vs adapted data -> report metric improvement.
  Save adapted data in repo so the core runs offline.

## CHOSEN APPROACH: "FireLine AI" (lightweight, feasible)
- Simulator: vectorised NumPy cellular automaton; spread probability from slope, wind alignment,
  fuel/vegetation, moisture. Fixed random seeds for reproducibility.
- Predictor: LightGBM or sklearn gradient boosting for ignition/burn probability; Monte Carlo
  ensemble of simulations gives propagation risk map.
- Agents: N units with speed, water capacity, cooldown. Baseline = nearest-fire greedy.
  Optimised = risk-weighted assignment (SciPy linear_sum_assignment) to predicted fire front /
  high-risk cells, replanned each step.
- Evaluation: same seeds for both strategies, 20-50 runs, report mean +/- std of burned area,
  containment time, resource use, travel distance.
- UI: Streamlit, side-by-side baseline vs optimised animation, risk heatmap, metrics table,
  wind/weather sliders for adaptability demo.

## Team and roles
- [A] Data + ML + Adaption:
- [B] Simulator:
- [C] Agents + optimiser + evaluation:
- [D] UI + docs + pitch:

## Timeline (Hour 0 = PS received)
- H0-2 plan, data inspection, Adaption signup | H2-8 cleaning, simulator v1, model v1, baseline agents
- H8-12 optimiser, evaluation harness | H12 bonus challenge | H12-18 UI, tuning, Adaption results
- H18-21 freeze features, README, results table | H21-24 demo video, pitch practice

## Progress
- Done: repo created, README + CONTEXT drafted
- In progress: [fill in]
- Next: register on Adaption via referral link, get datasets, inspect them

## Decisions and blockers
[fill in]

## Current hackathon hour: [fill in]

## Instruction for Claude
Continue helping me with this hackathon project from this point. Be concise, give step-by-step
actions, and don't restart from scratch.
