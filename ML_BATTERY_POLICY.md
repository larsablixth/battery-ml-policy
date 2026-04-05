# ML Battery Control Policy — Project Plan

**Goal**: Train a machine learning model that learns when to charge and discharge
a home battery, using 24-hour ahead spot prices (available from ENTSO-E by ~13:00
each day) plus real-time state (SOC, solar, load, temperature) to make hourly
decisions — without running a full optimization at runtime.

**Why**: The existing greedy simulator in `batteri.py` already makes near-optimal
decisions, but requires full-day lookahead at simulation time. An ML model trained
on simulator output can replicate this behavior as a real-time policy — and the
process of building it is a hands-on introduction to supervised ML on tabular data.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Phase 1: Data Extraction](#2-phase-1-data-extraction)
3. [Phase 2: Feature Engineering](#3-phase-2-feature-engineering)
4. [Phase 3: Model Training](#4-phase-3-model-training)
5. [Phase 4: Evaluation](#5-phase-4-evaluation)
6. [Phase 5: Integration](#6-phase-5-integration)
7. [Phase 6: Future Directions](#7-phase-6-future-directions)
8. [File Structure](#8-file-structure)
9. [Dependencies](#9-dependencies)
10. [Key Design Decisions](#10-key-design-decisions)
11. [Data Exchange — What Crosses the Boundary](#11-data-exchange--what-crosses-the-boundary)
12. [Repository Placement](#12-repository-placement)
13. [Hardware Requirements](#13-hardware-requirements)

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│  TRAINING PIPELINE (offline, runs once + periodically)          │
│                                                                 │
│  Historical data (3 years)                                      │
│  ├── Spot prices (SE3, 2023-2026)                               │
│  ├── Consumption (Tibber / Vattenfall hourly)                   │
│  ├── Solar production (PVGIS / real inverter data)              │
│  └── Weather (SMHI hourly temperatures)                         │
│               ↓                                                 │
│  Run existing batteri.py simulator → SlotResult per hour        │
│               ↓                                                 │
│  Feature engineering → training DataFrame                       │
│               ↓                                                 │
│  Train XGBoost model → model.pkl                                │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  INFERENCE (daily, after 13:00 when tomorrow's prices arrive)   │
│                                                                 │
│  Tomorrow's 24h prices (ENTSO-E)                                │
│  + Current SOC                                                  │
│  + Solar forecast (PVGIS or weather-based)                      │
│  + Load forecast (seasonal profile)                             │
│               ↓                                                 │
│  Build 24 feature rows (one per hour)                           │
│               ↓                                                 │
│  model.predict() → net_power_kw per hour                        │
│               ↓                                                 │
│  Schedule: [+5.0, +5.0, 0, 0, -4.2, -4.2, ...]                 │
│  (positive=charge, negative=discharge, zero=idle)               │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. Phase 1: Data Extraction

### 2.1 What we need

Run the existing simulator over all available historical data and capture every
`SlotResult` as a labeled training example. Each hour = one row.

With 3 years of data: ~26,000 rows (3 × 365 × 24). Plenty for XGBoost.

### 2.2 New file: `ml_generate_dataset.py`

```python
"""
Runs the full batteri.py simulator over historical data and saves
each hourly slot as a labeled training example.

Usage:
    python ml_generate_dataset.py --zone SE3 --output ml_training_data.parquet
"""
```

**Steps**:

1. Load historical spot prices from `.price_cache/` or `historik_SE3_3ar.csv`
2. Load consumption profile (seasonal from Vattenfall/Tibber, or synthetic)
3. Load solar production (PVGIS hourly dict for the relevant years)
4. Load SMHI temperature data for the period
5. Build a `BatteryConfig` matching your actual setup:
   - `capacity_kwh = 32.15` (NKON ESS Pro)
   - `max_charge_kw = 15.0`
   - `max_discharge_kw = 15.0`
   - `efficiency = 0.90`
   - `fuse_amps = 25`
   - `phases = 3`
6. Build a `Tidstariff` for Vattenfall (the tariff you actually have)
7. **For each day** in the date range:
   - Extract 24 price rows for that day
   - Call `simulate(day_prices, config, tariff, solar)` → `SimResult`
   - For each slot in `result.slots`, extract raw values + features (see Phase 2)
   - Append to dataset
8. Save as Parquet (efficient columnar format, fast to reload)

### 2.3 SlotResult fields to extract directly

These become raw columns before feature engineering:

| Column | Source | Notes |
|--------|--------|-------|
| `date` | `slot.date` | "YYYY-MM-DD" |
| `hour` | `slot.hour` | "HH:00" → int 0-23 |
| `spot_price_sek` | `slot.sek_per_kwh` | Raw spot |
| `grid_fee_ore` | `slot.grid_fee_ore` | Tariff transfer fee |
| `total_cost_ore` | `slot.total_cost_ore` | spot + grid + tax |
| `solar_kw` | `slot.solar_kw` | Actual solar at this hour |
| `soc_before` | `slot.soc_before` | Battery SOC 0.0-1.0 |
| `soc_after` | `slot.soc_after` | After action |
| `power_kw` | `slot.power_kw` | Magnitude of action |
| `action` | `slot.action` | "charge"/"discharge"/"idle"/"solar_charge" |
| `is_peak_hour` | computed | `tariff.is_peak_hour(date, hour)` |

### 2.4 Target variable

From the raw fields, compute:

```python
def compute_target(slot) -> float:
    if slot.action in ("charge", "solar_charge"):
        return +slot.power_kw     # positive = charging
    elif slot.action == "discharge":
        return -slot.power_kw     # negative = discharging
    else:
        return 0.0                # idle
```

This single continuous output (`net_power_kw`) captures all three decisions in
one number. The model learns to output +5 when it should charge hard, -4.2 when
it should discharge, and 0 when nothing should happen.

---

## 3. Phase 2: Feature Engineering

### 3.1 New file: `ml_features.py`

All feature construction lives here so training and inference use identical code.

```python
def build_features(
    hour: int,                        # 0-23
    date: str,                        # "YYYY-MM-DD"
    day_prices: list[float],          # 24 spot prices for this day (SEK/kWh)
    day_fees: list[float],            # 24 total grid fees (öre/kWh)
    soc: float,                       # current battery SOC 0.0-1.0
    solar_kw: float,                  # solar production this hour
    solar_remaining_kwh: float,       # expected solar energy left today
    load_kw: float,                   # expected load this hour
    config: BatteryConfig,
) -> dict:
    ...
```

### 3.2 Feature groups

**Price features (day-aware — the model sees the full 24h curve)**

| Feature | Formula | Why |
|---------|---------|-----|
| `price_now` | `day_prices[hour]` | Current spot price |
| `price_rank` | rank of `price_now` among all 24 (1=cheapest) | Relative position |
| `price_percentile` | `price_rank / 24` | Normalized 0-1 |
| `price_min` | `min(day_prices)` | Day's floor |
| `price_max` | `max(day_prices)` | Day's ceiling |
| `price_spread` | `price_max - price_min` | Arbitrage opportunity |
| `price_mean` | `mean(day_prices)` | Day's average |
| `price_vs_mean` | `price_now - price_mean` | Deviation |
| `price_vs_min` | `price_now - price_min` | Distance from floor |
| `price_vs_max` | `price_max - price_now` | Distance from ceiling |
| `price_cheap_hours_left` | hours remaining today with price < mean | Opportunity remaining |
| `price_expensive_hours_left` | hours remaining today with price > mean | Discharge window left |
| `price_next_3h_avg` | avg of next 3 hours | Short-term trend |
| `price_prev_3h_avg` | avg of prev 3 hours | Recent trend |
| `spread_covers_efficiency` | `price_spread > price_min / efficiency` | Is arbitrage worthwhile? |

**SOC features (battery state)**

| Feature | Formula | Why |
|---------|---------|-----|
| `soc` | raw 0.0-1.0 | Current charge level |
| `soc_usable_kwh` | `soc × usable_kwh` | Energy in kWh terms |
| `soc_headroom_kwh` | `(1-soc) × usable_kwh` | Room to charge |
| `soc_is_high` | `soc > 0.8` | Boolean: mostly full |
| `soc_is_low` | `soc < 0.2` | Boolean: nearly empty |

**Solar features**

| Feature | Formula | Why |
|---------|---------|-----|
| `solar_kw` | current production | Solar competing with grid charge |
| `solar_remaining_kwh` | sum of solar forecast for h+1..23 | Will solar fill battery later? |
| `solar_pct_of_capacity` | `solar_remaining / usable_kwh` | Can solar alone fill battery? |
| `is_solar_hour` | `solar_kw > 0.5` | Currently producing |

**Time features**

| Feature | Notes |
|---------|-------|
| `hour` | 0-23 |
| `hour_sin` | `sin(2π × hour / 24)` — cyclic encoding |
| `hour_cos` | `cos(2π × hour / 24)` — cyclic encoding |
| `month` | 1-12 |
| `month_sin` | cyclic encoding |
| `month_cos` | cyclic encoding |
| `is_weekday` | Mon-Fri = 1 |
| `is_peak_hour` | tariff peak hour boolean |

**Load features**

| Feature | Notes |
|---------|-------|
| `load_kw` | Expected household load this hour |
| `grid_headroom_kw` | `grid_max_kw - load_kw` — space to charge |

**Total features**: approximately 35.

### 3.3 Why cyclic encoding for hour and month?

Hour 23 and hour 0 are adjacent in real life, but numerically they're far apart (23
vs 0). Cyclic encoding (sin/cos pair) makes them neighbors in feature space, which
helps tree-based models split correctly.

---

## 4. Phase 3: Model Training

### 4.1 New file: `ml_train.py`

```python
"""
Trains an XGBoost regressor on the generated dataset.

Usage:
    python ml_train.py --input ml_training_data.parquet --output ml_model.pkl
"""
```

### 4.2 Train/validation split strategy

**Do NOT use random split** — this would leak future prices into training.

Instead use a **time-based split**:

```
Training:    2023-01-01 → 2025-06-30  (~2.5 years)
Validation:  2025-07-01 → 2025-12-31  (~6 months)
Test:        2026-01-01 → 2026-03-31  (~3 months, held out until final eval)
```

This mimics real deployment: model is trained on the past, evaluated on the future.

### 4.3 Model choice: XGBoost Regressor

XGBoost is the right starting point because:
- Handles tabular data better than neural networks at this scale
- No feature scaling required
- Built-in handling of feature importance (tells you which features matter)
- Fast to train (seconds, not hours)
- Robust to outliers and missing values

```python
from xgboost import XGBRegressor

model = XGBRegressor(
    n_estimators=500,        # number of trees
    max_depth=6,             # tree depth (start here, tune later)
    learning_rate=0.05,      # smaller = more trees needed but generalizes better
    subsample=0.8,           # row sampling per tree (reduces overfitting)
    colsample_bytree=0.8,    # feature sampling per tree
    min_child_weight=5,      # prevents overfitting on rare combinations
    objective="reg:squarederror",
    random_state=42,
)
```

### 4.4 Output clamping

After prediction, clamp the output to physical limits:

```python
def clamp_prediction(raw_kw: float, soc: float, config: BatteryConfig) -> float:
    if raw_kw > 0:  # charging
        max_charge = min(config.max_charge_kw, config.grid_headroom_kw)
        return min(raw_kw, max_charge)
    elif raw_kw < 0:  # discharging
        max_discharge = min(config.max_discharge_kw,
                            soc * config.usable_kwh)  # can't discharge below min_soc
        return max(raw_kw, -max_discharge)
    return 0.0
```

### 4.5 Training output

`ml_model.pkl` — contains:
- Trained XGBoost model
- Feature column names (in training order)
- `BatteryConfig` parameters used during training
- Training date range
- Validation metrics

Saved with `joblib.dump()`.

---

## 5. Phase 4: Evaluation

### 5.1 New file: `ml_evaluate.py`

Answers the key question: **does the ML schedule make as much money as the optimal simulator?**

**Metrics**:

| Metric | What it tells you |
|--------|------------------|
| MAE on `net_power_kw` | How accurately does the model match the exact kW? |
| Action agreement (%) | How often does the model pick the same action class (charge/discharge/idle)? |
| Simulated profit (ML schedule) | Run the simulator *constrained* to the ML decisions, measure SEK saved |
| Simulated profit (optimal) | Run the unconstrained simulator, measure SEK saved |
| Efficiency ratio | `ML profit / optimal profit` — target > 90% |

### 5.2 Profit simulation from ML schedule

The cleanest evaluation: take the ML model's 24 hourly decisions, feed them
into `batteri.py` as a *fixed schedule* (not re-optimized), and measure the
actual financial outcome. Compare to what the greedy optimizer achieved.

If the ML model captures 92% of the optimal profit, that's excellent for a
first version.

### 5.3 Feature importance plot

XGBoost provides feature importance built-in. Expect:
- `price_spread` and `price_rank` to dominate
- `soc` to be important (can't discharge an empty battery)
- `solar_remaining_kwh` to matter in summer months
- `is_peak_hour` to appear for Tidstariff scenarios

Visualize with a horizontal bar chart, save as `ml_feature_importance.png`.

### 5.4 Error analysis

Plot prediction errors over time. Look for:
- Worse performance in high-volatility periods (large price spikes)
- Worse performance in summer (solar interaction harder to learn)
- Systematic bias: does the model charge too aggressively? Too conservatively?

---

## 6. Phase 5: Integration

### 6.1 New file: `ml_policy.py`

The inference interface — what the energy scheduler (or a daily script) calls.

```python
class BatteryPolicy:
    """
    Wraps a trained ML model with the feature engineering pipeline.
    Given tomorrow's prices and current state, returns a 24-hour schedule.
    """

    def __init__(self, model_path: str = "ml_model.pkl"):
        self.model, self.config_meta = joblib.load(model_path)

    def plan_day(
        self,
        day_prices: list[float],          # 24 spot prices SEK/kWh
        day_fees: list[float],            # 24 grid fees öre/kWh
        initial_soc: float,               # battery SOC at start of day
        solar_forecast: list[float],      # 24h solar forecast kW
        load_forecast: list[float],       # 24h load forecast kW
        date: str,                        # "YYYY-MM-DD"
        config: BatteryConfig,
    ) -> list[float]:
        """
        Returns a 24-element list of net_power_kw.
        Positive = charge, negative = discharge, zero = idle.
        SOC is propagated hour by hour through the schedule.
        """
        schedule = []
        soc = initial_soc

        for hour in range(24):
            solar_remaining = sum(solar_forecast[hour+1:])
            features = build_features(
                hour=hour,
                date=date,
                day_prices=day_prices,
                day_fees=day_fees,
                soc=soc,
                solar_kw=solar_forecast[hour],
                solar_remaining_kwh=solar_remaining,
                load_kw=load_forecast[hour],
                config=config,
            )
            raw = self.model.predict([list(features.values())])[0]
            clamped = clamp_prediction(raw, soc, config)
            schedule.append(clamped)

            # Update SOC for next hour
            if clamped > 0:
                soc += clamped * config.efficiency / config.usable_kwh
            elif clamped < 0:
                soc += clamped / config.efficiency / config.usable_kwh
            soc = max(config.min_soc, min(config.max_soc, soc))

        return schedule
```

### 6.2 Daily workflow

```
13:00  ENTSO-E prices for tomorrow arrive
         ↓
       ml_policy.BatteryPolicy.plan_day(tomorrow_prices, ...) 
         ↓
       24-element schedule written to JSON
         ↓
       Deye inverter updated via Modbus TCP (from ESP32 energy scheduler)
```

### 6.3 Comparison mode in energikalkyl UI

Add a toggle in the Streamlit app's results section:

```
[◉ Optimal simulator]  [○ ML policy]
```

When ML policy is selected, run `BatteryPolicy.plan_day()` for each day instead
of `simulate()`, and show the resulting profit side-by-side. This makes the
efficiency loss (if any) immediately visible.

---

## 7. Phase 6: Future Directions

### 7.1 Sequence-aware model (LSTM)

XGBoost treats each hour independently. An LSTM (Long Short-Term Memory neural
network) explicitly models the sequence across the 24 hours — it "remembers" that
it charged at 3am when deciding whether to discharge at 15:00.

Implement with PyTorch or Keras. Likely gives 2-5% improvement at the cost of
significantly more complexity.

### 7.2 Reinforcement learning

Instead of imitating the simulator, train an RL agent that learns from its own
experience. The agent receives a reward equal to money saved each hour, and learns
to maximize cumulative reward over the day.

This is more complex (needs a training environment wrapping `batteri.py`) but
can potentially exceed the greedy simulator's performance because it learns to
consider actions the greedy algorithm doesn't explore.

Framework: Stable-Baselines3 (PPO or SAC algorithm).

### 7.3 Incorporating weather uncertainty

The current model takes solar forecast as a given. In deployment, the solar
forecast itself is uncertain. Train on noisy solar forecasts (add Gaussian noise
to historical solar data) to make the model robust to forecast errors.

### 7.4 Multi-day planning

Some scenarios (multi-day low-price period, expected weekend pattern) benefit
from planning across 48-72 hours. Extend `plan_day()` to `plan_horizon()` with
a rolling 48h window.

---

## 8. File Structure

```
energikalkyl/
├── ml_generate_dataset.py   # Phase 1: Run simulator, collect training data
├── ml_features.py           # Phase 2: Feature engineering (shared train/infer)
├── ml_train.py              # Phase 3: Train XGBoost model
├── ml_evaluate.py           # Phase 4: Evaluate vs optimal simulator
├── ml_policy.py             # Phase 5: Inference interface
├── ml_model.pkl             # Trained model (git-ignored, generated artifact)
├── ml_training_data.parquet # Generated dataset (git-ignored)
├── ml_feature_importance.png # Generated chart (committed for reference)
└── ML_BATTERY_POLICY.md     # This document
```

Add to `.gitignore`:
```
ml_model.pkl
ml_training_data.parquet
```

---

## 9. Dependencies

Add to `requirements.txt`:

```
xgboost>=2.0          # Main model
joblib>=1.3           # Model serialization
pyarrow>=14.0         # Parquet file support (fast column storage)
scikit-learn>=1.4     # Train/test split utilities, metrics
matplotlib>=3.8       # Feature importance plots
```

---

## 10. Key Design Decisions

1. **Single continuous output** (`net_power_kw`) rather than 3-class classification.
   The model can output fractional power levels, which is physically correct —
   you don't always want to charge at max rate.

2. **Full 24h price vector as input**. The model sees all of tomorrow's prices for
   every hourly decision. This is the key advantage over a real-time controller
   that only knows the current price.

3. **SOC propagated sequentially during inference**. Hour 1's decision affects
   hour 2's SOC input. The model was trained this way (SOC before action, not
   SOC at start of day), so inference must replicate this.

4. **Time-based train/val/test split**. Random splits would leak future data.
   Always split on calendar time.

5. **Imitating the simulator, not the optimal theoretical schedule**. The
   simulator already approximates optimal. Training to imitate it is tractable
   and produces a deployable policy without needing to solve an optimization
   problem at runtime.

6. **XGBoost before LSTM**. Simpler model, interpretable, fast. Establish a
   strong baseline before adding sequence complexity.

7. **Clamping to physical limits in inference**. The model may predict +7 kW
   when the fuse only allows +5 kW. Always clamp post-prediction.

8. **Shared `ml_features.py`** between training and inference prevents the most
   common ML deployment bug: training and serving compute features differently.

---

---

## 11. Data Exchange — What Crosses the Boundary

Understanding what data flows into and out of the model each day is important
for deployment. The good news: almost everything already exists in the system.

### 11.1 Inputs (daily, after 13:00 when tomorrow's prices arrive)

| Data | Already available? | Source | Format |
|------|--------------------|--------|--------|
| Tomorrow's 24h spot prices | ✅ Yes | `.price_cache/` via elprisetjustnu.se | JSON per day |
| Grid fees per hour | ✅ Yes | Computed from `tariff.py` | Computed on the fly |
| Solar forecast (24h) | ✅ Yes | `pvgis_source.py` seasonal model | Dict hour→kW |
| Load forecast (24h) | ✅ Yes | `seasonal_profile` from consumption data | Dict month→hour→kW |
| Current battery SOC | ❌ **New** | Live Modbus read from Deye 12K | Float 0.0–1.0 |

The only genuinely new data requirement is the **current SOC**. The ESP32
energy scheduler already communicates with the Deye via Modbus TCP (port 5200)
to send charge/discharge commands — reading the SOC register is one additional
call using the same connection.

### 11.2 Output

A single JSON file written once per day after 13:00:

```json
{
  "date": "2026-04-06",
  "generated_at": "2026-04-05T13:32:00",
  "schedule": [
    {"hour": 0, "net_power_kw": 5.0},
    {"hour": 1, "net_power_kw": 5.0},
    {"hour": 2, "net_power_kw": 0.0},
    {"hour": 23, "net_power_kw": -4.2}
  ]
}
```

Positive = charge from grid, negative = discharge to house, zero = idle.

The ESP32 fetches this file via HTTP at the start of each hour, reads the
current hour's `net_power_kw`, and issues the corresponding Modbus command
to the Deye. No optimization runs on the ESP32 — it just executes.

### 11.3 The model artifact itself

`ml_model.pkl` (~1–5 MB) is a static file generated during training and
deployed to the companion server. It does not change day to day. It should
be retrained periodically (e.g., quarterly) as more historical data accumulates
or if your setup changes (new battery size, solar panels added, etc.).

---

## 12. Repository Placement

### 12.1 Why not the ESP32 firmware?

The ESP32 cannot run an XGBoost model — it has insufficient RAM and no
floating-point-intensive ML runtime. The firmware's role stays exactly what
it is today: fetch a schedule, execute it via Modbus, manage timing.

### 12.2 The two candidates

**Option A: `energikalkyl` repo**

Fits if you think of the ML model as a natural extension of the simulation
tool — it was trained on `batteri.py` output and shares all the same feature
logic. The `energikalkyl` codebase already contains everything needed for
training (prices, consumption, solar, weather).

Downside: `energikalkyl` is a Streamlit analysis tool. The daily inference
script is an operational component, which feels different.

**Option B: `energy-scheduler` repo**

Fits if you think of "what does the battery do today" as a single concern
that belongs in one place — the scheduler owns both the planning (ML model)
and the execution (ESP32 firmware + Modbus).

Downside: training code pulls in heavy dependencies (XGBoost, pandas, pyarrow)
that have nothing to do with embedded C++.

### 12.3 Recommended structure

The cleanest solution keeps training in `energikalkyl` (where all the data
already is) and deployment in `energy-scheduler` as a companion Python service:

```
energikalkyl/                    ← training lives here (where the data is)
├── ml_generate_dataset.py
├── ml_features.py
├── ml_train.py
├── ml_evaluate.py
└── ml_model.pkl                 ← trained artifact, git-ignored

energy-scheduler/
├── firmware/                    ← ESP32 C++/FreeRTOS (unchanged)
│   └── src/main.cpp
└── companion/                   ← new: Python service on home server
    ├── ml_features.py           ← copied from energikalkyl
    ├── ml_policy.py
    ├── daily_planner.py         ← runs at 13:30 via systemd timer
    ├── ml_model.pkl             ← deployed artifact (copied after training)
    └── schedule.json            ← written daily, fetched by ESP32 via HTTP
```

`daily_planner.py` is a small script triggered by a systemd timer at 13:30
(same timing as the existing ENTSO-E price fetch). It reads tomorrow's prices,
calls `BatteryPolicy.plan_day()`, and writes `schedule.json` to a location
the ESP32 can reach via HTTP.

---

## 13. Hardware Requirements

### 13.1 What the model actually needs

XGBoost inference on 35 features, run once per day, producing 24 numbers.
This executes in **under 10 milliseconds on any modern CPU**. It is not a
large language model. It is not image recognition. It requires no GPU, no
neural processing unit, no dedicated AI hardware.

### 13.2 Hardware comparison

| Hardware | Cost | Capable? | Notes |
|----------|------|----------|-------|
| ESP32 | — | ❌ No | Insufficient RAM for XGBoost runtime |
| Raspberry Pi 4 | ~35€ | ✅ Yes | Massively overqualified, runs in milliseconds |
| Home Assistant server | 0€ extra | ✅ Yes | Already running 24/7, ideal host |
| Dedicated AI chip (Hailo, Coral) | 70–150€ | ✅ Yes | Complete overkill for this workload |
| Windows laptop (existing) | 0€ extra | ✅ Yes | Works, but must stay on 24/7 |

### 13.3 Recommended host: Home Assistant server

The companion Python service should run on whatever machine already hosts
Home Assistant — it runs 24/7, is already on the home network, and a
systemd timer alongside existing services costs nothing to add.

A `pip install xgboost pandas` on that machine is all the infrastructure
needed.

### 13.4 When dedicated AI hardware would make sense

An AI accelerator chip (e.g., Hailo-8 on Raspberry Pi 5, ~150€) becomes
relevant if the project evolves toward:

- A **neural network** (LSTM or Transformer) replacing XGBoost — these
  benefit meaningfully from hardware acceleration at inference time.
- A **home energy model** doing continuous real-time inference (predicting
  heat pump consumption from weather every 15 minutes across multiple systems).
- **Reinforcement learning** with a deep neural network policy that needs
  to re-plan frequently throughout the day.

Buy dedicated hardware when you have outgrown the existing machine — at
that point you will also know exactly what compute profile you need.
XGBoost trained on 3 years of hourly data does not reach that threshold.

---

*Plan version: 1.1 — 2026-04-05*
*Branch: ml-battery-policy*
