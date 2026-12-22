
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ============================================================
# 1. FIRE RISK MAP
# ============================================================

def risk_map(grid, env):

    veg = grid["vegetation"]
    moist = grid["moisture"]
    slope = grid["slope"] / 45

    temp = np.clip(
        (env["temperature"] - 10) / 38, 0, 1
    )

    wind = np.clip(
        env["wind_speed"] / 60, 0, 1
    )

    humidity = 1 - env["humidity"] / 100

    risk = (
        0.24 * veg
        + 0.20 * (1 - moist)
        + 0.18 * slope
        + 0.16 * temp
        + 0.16 * wind
        + 0.06 * humidity
    )

    return np.clip(risk, 0, 1)


# ============================================================
# 2. MACHINE LEARNING FEATURES
# ============================================================

def _features(grid, env):

    shape = grid["elevation"].shape

    return np.stack([
        grid["elevation"] / 1800,
        grid["slope"] / 45,
        grid["vegetation"],
        grid["moisture"],

        np.full(shape, env["temperature"] / 50),
        np.full(shape, env["wind_speed"] / 60),
        np.full(shape, env["humidity"] / 100)

    ], axis=-1)


# ============================================================
# 3. TRAIN RANDOM FOREST PREDICTOR
# ============================================================

def train_predictor(grid, env):

    X = _features(grid, env).reshape(-1, 7)

    risk = risk_map(grid, env).ravel()

    # Synthetic proxy targets when historical labels
    # are not available.

    rng = np.random.default_rng(11)

    y = (
        risk + rng.normal(0, 0.055, len(risk)) > 0.53
    ).astype(int)

    Xtr, Xte, ytr, yte = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(Xtr, ytr)

    accuracy = accuracy_score(
        yte,
        model.predict(Xte)
    )

    feature_names = [
        "elevation",
        "slope",
        "vegetation",
        "moisture",
        "temperature",
        "wind speed",
        "humidity"
    ]

    return model, accuracy, feature_names


# ============================================================
# 4. FIRE SPREAD PROBABILITY
# ============================================================

def _spread_probability(risk, grid, env, dy, dx):

    angle = np.degrees(
        np.arctan2(dx, -dy)
    ) % 360

    diff = np.radians(
        (angle - env["wind_dir"] + 180) % 360 - 180
    )

    wind_factor = (
        1 + 0.75 * np.cos(diff)
        * min(env["wind_speed"] / 40, 1)
    )

    uphill = np.maximum(
        0,
        (
            grid["elevation"]
            - np.roll(
                grid["elevation"],
                shift=(dy, dx),
                axis=(0, 1)
            )
        ) / 500
    )

    probability = (
        (0.06 + 0.34 * risk)
        * wind_factor
        * (1 + 0.35 * uphill)
        * (1 - grid["moisture"] * 0.55)
    )

    return np.clip(probability, 0, 0.85)


# ============================================================
# 5. WILDFIRE SIMULATION
# ============================================================

def simulate(
    grid,
    env,
    strategy="optimized",
    steps=24,
    units=4
):

    rng = np.random.default_rng(2026)

    risk = risk_map(grid, env)

    fire = grid["initial_fire"].astype(bool).copy()

    rows, cols = fire.shape

    if not fire.any():
        fire[rows // 2, cols // 2] = True

    agents = [
        (
            min(rows - 1, int(rows * (0.125 + i * 0.21875))),
            min(cols - 1, int(cols * (0.125 + (i % 2) * 0.6875)))
        )
        for i in range(units)
    ]

    initial = fire.copy()

    burned = fire.copy()

    frames = []

    used = 0
    travel = 0
    contained = None

    cooldown = [0 for _ in agents]

    neighbors = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1)
    ]

    # Simulation loop

    for t in range(steps):

        fy, fx = np.where(fire)

        if len(fx) == 0:

            contained = (
                t * 10 if contained is None else contained
            )

            frames.append({
                "fire": fire.copy(),
                "agents": agents.copy()
            })

            break

        new_agents = []

        for idx, (ay, ax) in enumerate(agents):

            # ----------------------------------------
            # BASELINE STRATEGY
            # ----------------------------------------

            if strategy == "baseline":

                target_idx = np.argmin(
                    (fy - ay) ** 2 + (fx - ax) ** 2
                )

                ty = int(fy[target_idx])
                tx = int(fx[target_idx])

            # ----------------------------------------
            # OPTIMIZED STRATEGY
            # ----------------------------------------

            else:

                scores = (
                    risk[fy, fx]
                    + 0.15 / (
                        1 + np.sqrt(
                            (fy - ay) ** 2
                            + (fx - ax) ** 2
                        )
                    )
                )

                target_idx = int(np.argmax(scores))

                ty = int(fy[target_idx])
                tx = int(fx[target_idx])

            # Move firefighting unit

            ny = ay + int(np.sign(ty - ay))
            nx = ax + int(np.sign(tx - ax))

            travel += abs(ny - ay) + abs(nx - ax)

            new_agents.append((ny, nx))

            # ----------------------------------------
            # FIRE SUPPRESSION
            # ----------------------------------------

            radius = 2 if strategy == "optimized" else 1

            if cooldown[idx] <= 0:

                y0 = max(0, ny - radius)
                y1 = min(rows, ny + radius + 1)

                x0 = max(0, nx - radius)
                x1 = min(cols, nx + radius + 1)

                patch = fire[y0:y1, x0:x1]

                before = int(patch.sum())

                if before:

                    patch[:] = False

                    used += before

                    cooldown[idx] = 1

            else:

                cooldown[idx] -= 1

        agents = new_agents

        # --------------------------------------------
        # FIRE PROPAGATION
        # --------------------------------------------

        nxt = fire.copy()

        for dy, dx in neighbors:

            shifted = np.roll(
                np.roll(fire, dy, axis=0),
                dx,
                axis=1
            )

            probability = _spread_probability(
                risk,
                grid,
                env,
                dy,
                dx
            )

            # Prevent wrap-around propagation

            if dy == -1:
                shifted[-1, :] = False

            if dy == 1:
                shifted[0, :] = False

            if dx == -1:
                shifted[:, -1] = False

            if dx == 1:
                shifted[:, 0] = False

            ignition = (
                shifted
                & (~fire)
                & (
                    rng.random((rows, cols))
                    < probability
                )
            )

            nxt |= ignition

        # Preserve existing boundary fire cells

        nxt[0, :] |= fire[0, :]
        nxt[-1, :] |= fire[-1, :]

        nxt[:, 0] |= fire[:, 0]
        nxt[:, -1] |= fire[:, -1]

        fire = nxt

        burned |= fire

        frames.append({
            "fire": fire.copy(),
            "agents": agents.copy()
        })

    # ====================================================
    # 6. CORRECT BURNED AREA CALCULATION
    # ====================================================

    burned_count = int(np.sum(burned))

    # Each grid cell represents 100 m x 100 m.
    # Therefore, one cell = 1 hectare.

    burned_area_ha = float(burned_count)

    return {
        "frames": frames,

        "burned_cells": burned_count,

        # Numeric value for comparison and charts
        "burned_area_ha": burned_area_ha,

        # Boolean array preserved for visualization
        "burned_mask": burned.copy(),

        "initial_fire": initial.copy(),

        "containment_min": (
            contained
            if contained is not None
            else steps * 10
        ),

        "resource_units": used,

        "travel_cells": travel,

        "strategy": strategy
    }


# ============================================================
# 7. BASELINE VS AI-ASSISTED COMPARISON
# ============================================================

def getattr_metric(data, key):

    value = data[key]

    # Convert Boolean arrays into numeric counts
    # for compatibility with older simulation results.

    if isinstance(value, np.ndarray):

        if value.dtype == bool:
            return float(np.sum(value))

        return float(np.sum(value))

    if isinstance(value, (bool, np.bool_)):
        return int(value)

    return float(value)


def compare_runs(base, opt):

    rows = []

    metrics = [
        ("burned_area_ha", "Burned area (ha)"),
        ("containment_min", "Containment time (min)"),
        ("resource_units", "Suppression actions"),
        ("travel_cells", "Unit travel (cells)")
    ]

    # -----------------------------------------------
    # BUILD COMPARISON TABLE
    # -----------------------------------------------

    for metric, label in metrics:

        baseline_value = getattr_metric(base, metric)

        optimized_value = getattr_metric(opt, metric)

        rows.append({
            "Metric": label,
            "Strategy": "Baseline",
            "Value": baseline_value
        })

        rows.append({
            "Metric": label,
            "Strategy": "Optimized",
            "Value": optimized_value
        })

    # -----------------------------------------------
    # BURN REDUCTION
    # -----------------------------------------------

    br = getattr_metric(base, "burned_area_ha")

    orr = getattr_metric(opt, "burned_area_ha")

    if br > 0:

        burn_reduction = (
            (br - orr) / br
        ) * 100

    else:

        burn_reduction = 0.0

    # -----------------------------------------------
    # RESOURCE REDUCTION
    # -----------------------------------------------

    base_resources = getattr_metric(
        base, "resource_units"
    )

    opt_resources = getattr_metric(
        opt, "resource_units"
    )

    if base_resources > 0:

        resource_reduction = (
            (base_resources - opt_resources)
            / base_resources
        ) * 100

    else:

        resource_reduction = 0.0

    # -----------------------------------------------
    # RETURN RESULTS
    # -----------------------------------------------

    return {
        "rows": rows,

        "burn_reduction": float(burn_reduction),

        "resource_reduction": float(resource_reduction)
    }
