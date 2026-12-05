# Demo script (about two minutes)

Start the dashboard with `make demo` and open http://localhost:8501. Every number below is on screen;
read it from the page rather than from this script if the data source differs.

**1. Overview (20 s).** CreditLab asks how well repayment history predicts next-month default for
30,000 cardholders, and how far the portfolio tail-risk numbers can be trusted. Point to the tags:
observed, estimated, hypothetical, simulated. Only the PD is estimated from data.

**2. Models (20 s).** XGBoost reaches test AUC 0.790 against 0.780 for logistic regression; the
paired difference is +0.010 with a confidence interval above zero. KS slightly favours logistic
regression. Both models are calibrated to this sample. All choices were frozen on validation.

**3. Policy (15 s).** At the same retention (57.9%), the model's cohort is 2.4 points less risky
than a repayment-history rule. Random selection is a weak baseline; simple rules are the real test.

**4. Risk (25 s).** Switch between correlated and independent defaults. Expected loss is 69.9M
either way; the 99% VaR moves from 74.8M to 114.6M. Scroll to the contributions chart: low-PD bands
carry far more of the tail than of the average.

**5. Stress Lab (25 s).** Set the default odds multiplier to 1.5 and run. The baseline and the
scenario use the same random numbers; the 99% VaR rises from 114.2M to 140.9M (+23%). Note the
Monte Carlo standard error and the noise-free check under the chart.

**6. Uncertainty (15 s).** Correlation between 0.02 and 0.08 moves the 99% VaR across 36.1M;
re-estimating the model across 5.8M; simulation error across 2.3M. The assumptions decide the tail.

**7. Close (10 s).** Data & Method lists the limits: missed payment rather than charge-off, one
period, random splits, hypothetical money figures, and a test split viewed once before a disclosed
rule change.
