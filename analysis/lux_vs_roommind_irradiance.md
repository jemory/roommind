# Do the outdoor lux sensors track room solar gain better than RoomMind's irradiance?

**Short answer: yes on this week's data, with an important caveat about statistical certainty and shading.**

The provided lux series is a stronger predictor of the rooms' observed solar gain than either of the modeled irradiance signals in all four rooms. The advantage is largest and most consistent in the living room and kitchen, still clear for Emory's room by partial correlation, and small/uncertain for the office.

![Comparison of partial correlations by room](lux_vs_solar_gain.png)

## What was compared

- Four room exports: 2026-12-08 06:00 UTC to 2026-12-14 ~21:50 UTC (6.7 days, 2-5 min rows).
- `history(22).csv` contains **one** lux entity, `sensor.lux_smoothed` (~29.6k events). Daytime coverage is complete; gaps longer than 15 min occur only at night. If you actually have several lux sensors, the file contains only this one series.
- Diagnostics (`roommind_diagnostics(3).json`) provided the learned EKF parameters, room azimuths and 48-hour validation history.
- `solar_irradiance` in the room CSVs is the **house-wide modeled horizontal GHI / 1000**, built from clear-sky geometry and the weather entity's cloud cover. It is *not* the value each room's EKF trains on: the EKF uses oriented plane-of-array irradiance for the room's facade, multiplied by `1 - 0.85 * (1 - blind_position/100)` from the manual covers. I reconstructed that per-room signal from the logged GHI, solar geometry, azimuths and blind positions and validated it against diagnostics `model_solar` (960 overlapping points per room; mean absolute difference <= 0.002, max <= 0.013).

## How solar gain was inferred

Solar gain is not directly measured. For each room I used **passive daylight intervals**: mode idle (no heating, cooling or fan redistribution) with a 15-minute buffer from any active mode, averaging over 15-minute blocks (118 daylight blocks per room across 7 days). Using RoomMind's learned `U`, `U_house` and `Q_occupancy`, I predicted the temperature at the end of each block with solar set to zero, then defined the inferred solar-gain rate as:

`(observed T_end - predicted no-solar T_end) / dt_h`  [°C/h]

A regression then tested each candidate solar signal with the same controls: outdoor-to-room temperature gap, house-to-room gap and occupancy. The headline metric is the partial correlation with inferred solar gain. I also scored out-of-sample RMSE using leave-one-day-out validation.

## Results

| Room | Lux partial r | Modeled horizontal GHI partial r | Oriented POA (unshaded) partial r | Oriented POA x shade (actual EKF input) partial r | CV RMSE change vs no-solar: lux / GHI |
|---|---:|---:|---:|---:|---:|
| Office | **0.56** | 0.47 | 0.26 | 0.26 | +20% / +6% |
| Living room | **0.88** | 0.75 | 0.78 | 0.29 | +53% / +29% |
| Emory's room | **0.54** | 0.25 | 0.22 | 0.22 | +13% / -6% |
| Kitchen | **0.77** | 0.66 | 0.60 | 0.01 | +45% / +25% |

- Point estimates favor lux in every room.
- Partial correlations describe the share of the remaining (non-heat-loss, non-occupancy) variance explained: 31%, 77%, 30% and 59% for lux (office, living, emory, kitchen), versus 22%, 56%, 6% and 43% for the horizontal GHI.
- Uncertainty: day-cluster bootstrap 95% CI for the partial-r difference (lux minus GHI): office [-0.09, +0.20], living [-0.01, +0.21], emory [+0.00, +0.46], kitchen [-0.01, +0.26]. Leave-one-day-out partial-r favored lux on 6/7 days in the office and 7/7 in the other rooms. On CV squared error, the lux improvement over GHI was positive in all rooms and its 95% CI excluded zero for living and kitchen.
- Adding the horizontal GHI after lux adds essentially nothing (partial r between -0.12 and +0.08 across rooms).

## Why the current irradiance loses

1. **The actual EKF input is heavily shaded.** Manual blinds are closed around midday in the living room and kitchen; the 0.85-max-effectiveness shading factor reduces the regressor to 15% when closed. The data prefer a much weaker shade effect (about 0.3 effectiveness for the living room; essentially none for the kitchen). That attenuation and phase mismatch is why the actual oriented-and-shaded input is the weakest column for those rooms.
2. **The cloud model misses some day-scale variation.** On 2026-12-13 the modeled horizontal GHI averaged 0.142 (similar to the clear days 12-08 and 12-10), while lux averaged only 6.7 klux (similar to the dim day 12-09) and the inferred solar gain in every room was near zero or negative. Lux correctly indicated that the rooms were not getting sun.
3. **Orientation alone does not explain the lux win.** Sweeping every facade azimuth in 15-degree steps still leaves the best unshaded POA below lux in every room: office 0.39 at 195 deg (configured 225), living 0.78 at 165 deg (configured 180), Emory 0.36 at 135 deg (configured 180), kitchen 0.63 at 180 deg (configured 180/225), versus lux 0.56/0.88/0.54/0.77.

## Caveats

- **One week in winter, one lux series.** The result is based on 118 passive daylight blocks per room over 7 days. It should be rechecked across seasons and with active HVAC periods included; solar geometry and blind behavior will differ in summer.
- **The lux sensor's mounting/orientation is unknown.** At winter noon it reaches ~75,000 lux while modeled horizontal GHI is ~250 W/m2, far above the ~100-130 lux per W/m2 typical of a horizontal illuminance sensor. That hints at a south-facing/tilted or otherwise direct-sun sensor. If it faces south, its advantage over a model for a west-facing room may not generalize.
- **Lux is not irradiance.** It is already smoothed, has a different spectral response, and needs its own fitted scale rather than W/m2. The comparison is about predictive information, not unit conversion.
- **"Solar gain" is inferred from room air temperature**, so unmodeled heat sources, door openings and sensor noise are included in the residual. Using an independent, regression-fitted target (instead of the RoomMind-parameter target) reproduced the same ordering in every room.
- **Active circulation matters.** When the central fan is redistributing air, local solar heat is mixed through the house. Passive intervals isolate local solar gain; do not expect the same room-temperature response while the fan is running.

## Recommendation

The data support replacing or augmenting RoomMind's modeled solar regressor with the lux signal, but not as a blind drop-in that keeps the current shading math. Keep orientation/shading physically sensible: first re-examine the cover effectiveness assumption, because a 0.85 reduction when closed is inconsistent with the observed solar gain in the living room and kitchen. A sensible next experiment is to log both the lux series and `model_solar` per room for several weeks, then refit the solar coefficient against lux (with a separate brightness scale) and compare out-of-sample prediction error.

## Files

- [Comparison chart](lux_vs_solar_gain.png)
- Input data: the five CSVs in `~/Downloads/` (room exports and `history(22).csv`)
- Reference model: `roommind_diagnostics(3).json`
