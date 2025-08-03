# Task 2: Change Point Modeling of Brent Oil Prices

## Objective
To detect structural changes in Brent crude oil price behavior using change point modeling techniques. This helps identify potential impacts from major economic events.

## Files
- `task_2_change_point_modeling.ipynb`: Main notebook performing log return calculation, Bayesian change point detection, and result visualization.
- `crude_oil_prices.csv`: Daily Brent oil price data.
- `event_data.csv`: Curated dataset of 10–15 key global events (Task 1 output).

## Methods Used
- Calculated log returns of daily prices.
- Modeled returns using a Bayesian change point detection approach (PyMC3).
- Compared detected change point with real-world events.
- Visualized structural break in returns and possible correlations.

## Results
- Estimated change point occurred on `YYYY-MM-DD` (from model output).
- Visual overlay shows proximity to [insert relevant event].

## Limitations
- Change point detection shows **correlation**, not causation.
- Single change point may not capture multiple market regimes.
- Assumes normal distribution of returns before and after the change point.

## Next Steps
- Extend to multiple change points.
- Try alternative modeling like `Ruptures` or `BOCPD`.
- Quantitatively evaluate prediction intervals and forecasting performance.
