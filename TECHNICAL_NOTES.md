# FIRELINE technical notes

## Grid convention
Array indices are `(row=y, column=x)`. Each cell represents 100 m × 100 m. The time-step label is 10 minutes. The default seed ignition is at grid cell (32, 32) if the input has no observed fire flag.

## Current model
A local Random Forest is trained against synthetic proxy labels computed from normalized environmental variables. It is a working ML component for the prototype, but it must not be described as a model trained on organizer ground-truth labels unless that training is performed after the organizer data is available.

## Current spread approximation
Each burning cell can ignite its eight neighbors. Spread probability is influenced by a risk score, directional wind alignment, uphill gradient, and fuel moisture. This is a simplified cellular approximation, not a full fluid-dynamics or Rothermel fire-behavior model.

## Agent policy
Agents move one cell per simulated step toward either the nearest active fire (baseline) or a risk-weighted active cell (optimized). Suppression clears a local radius. This represents abstract suppression actions, not a calibrated water/foam consumption model.

## Evaluation
Burned cells are reported as approximate hectares because each 100 m × 100 m cell equals one hectare. Containment time is the first step where no active cells remain; if not contained within the horizon, the full horizon is reported. Travel is reported in grid-cell movement units.

## Before final judging
Replace proxy training labels with organizer historical fire/ignition labels where available. Validate coordinate projection and time alignment. Add exact resource capacity, cooldown, speed, and terrain movement constraints from organizer specifications when supplied.
