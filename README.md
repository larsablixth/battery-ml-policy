# battery-ml-policy

Machine learning model for home battery charge/discharge scheduling.

Learns when to charge and discharge a home battery using 24-hour ahead spot
prices (available from ENTSO-E by ~13:00 each day) plus real-time state
(battery SOC, solar production, household load).

## How it fits into the system

```
energikalkyl        → provides training data (prices, consumption, solar, weather)
battery-ml-policy   → trains the model, produces schedule.json daily
energy-scheduler    → ESP32 fetches schedule.json, executes via Modbus to Deye 12K
```

## Project plan

See [ML_BATTERY_POLICY.md](ML_BATTERY_POLICY.md) for the full design.

## Status

Planning phase. No code yet.
