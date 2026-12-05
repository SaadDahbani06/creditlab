-- CreditLab analytical queries on the star schema (creditlab_warehouse.duckdb).
-- Each query answers one question. Results are written to artifacts/metrics/warehouse_sql/ and
-- the key figures are reconciled against independent Python calculations
-- (creditlab.data.reconcile, tests/test_warehouse.py).
-- Conventions: descriptive analysis of borrower characteristics uses the TRAINING split only;
-- portfolio-risk queries use the 6,000-account TEST portfolio scored out of sample. Money columns
-- are HYPOTHETICAL (assumed LGD and EAD).

-- name: q01_split_overview
-- description: Are the three splits the same size and default rate we expect from a stratified 60/20/20 split?
SELECT
    a.split,
    count(*)                                          AS accounts,
    sum(f.observed_default)                           AS observed_defaults,
    round(avg(f.observed_default), 4)                 AS observed_default_rate,
    round(count(*) / sum(count(*)) OVER (), 4)        AS share_of_accounts
FROM dim_account a
JOIN fact_account_performance f USING (account_id)
GROUP BY a.split
ORDER BY CASE a.split WHEN 'train' THEN 1 WHEN 'validation' THEN 2 ELSE 3 END;

-- name: q02_default_by_latest_status
-- description: How does the observed default rate change with the September repayment status (training split)?
WITH status AS (
    SELECT
        CASE
            WHEN f.pay_0 <= -2 THEN '-2 (undocumented)'
            WHEN f.pay_0 = -1  THEN '-1 paid duly'
            WHEN f.pay_0 = 0   THEN '0 (undocumented)'
            WHEN f.pay_0 = 1   THEN '1 month late'
            WHEN f.pay_0 = 2   THEN '2 months late'
            ELSE '3+ months late'
        END AS september_status,
        least(greatest(f.pay_0, -2), 3) AS sort_key,
        f.observed_default
    FROM fact_account_performance f
    JOIN dim_account a USING (account_id)
    WHERE a.split = 'train'
)
SELECT
    september_status,
    count(*)                                   AS accounts,
    round(avg(observed_default), 4)            AS observed_default_rate,
    round(count(*) / sum(count(*)) OVER (), 4) AS share_of_accounts
FROM status
GROUP BY september_status, sort_key
ORDER BY sort_key;

-- name: q03_roll_rates_aug_to_sep
-- description: Given August's status, how often does September worsen, and what default rate follows (training split)?
WITH t AS (
    SELECT
        least(greatest(pay_2, 0), 3) AS aug_delay,
        least(greatest(pay_0, 0), 3) AS sep_delay,
        observed_default
    FROM fact_account_performance JOIN dim_account USING (account_id)
    WHERE split = 'train'
)
SELECT
    aug_delay,
    count(*)                                                        AS accounts,
    round(avg(CASE WHEN sep_delay > aug_delay THEN 1 ELSE 0 END), 4) AS share_worsened,
    round(avg(CASE WHEN sep_delay < aug_delay THEN 1 ELSE 0 END), 4) AS share_improved,
    round(avg(observed_default), 4)                                  AS observed_default_rate
FROM t
GROUP BY aug_delay
ORDER BY aug_delay;

-- name: q04_utilization_bands
-- description: Is higher credit utilization associated with higher observed default (training split)?
SELECT
    CASE
        WHEN util_1 < 0    THEN 'a. credit balance (< 0)'
        WHEN util_1 < 0.1  THEN 'b. 0-10%'
        WHEN util_1 < 0.5  THEN 'c. 10-50%'
        WHEN util_1 < 0.9  THEN 'd. 50-90%'
        WHEN util_1 <= 1.0 THEN 'e. 90-100%'
        ELSE 'f. over limit (> 100%)'
    END                                        AS utilization_band,
    count(*)                                   AS accounts,
    round(avg(observed_default), 4)            AS observed_default_rate,
    round(median(util_1), 3)                   AS median_utilization
FROM fact_account_performance JOIN dim_account USING (account_id)
WHERE split = 'train'
GROUP BY utilization_band
ORDER BY utilization_band;

-- name: q05_risk_deciles_primary
-- description: Does the primary model rank risk well on the test portfolio? Default rate, capture and lift by PD decile.
WITH scored AS (
    SELECT p.account_id, p.pd, f.observed_default, e.ead_ntd, e.expected_loss_ntd,
           ntile(10) OVER (ORDER BY p.pd DESC, p.account_id) AS decile
    FROM fact_model_predictions p
    JOIN dim_model m USING (model_id)
    JOIN fact_account_performance f USING (account_id)
    JOIN fact_account_exposure e USING (account_id)
    WHERE m.is_primary AND p.split = 'test'
), d AS (
    SELECT decile, count(*) AS accounts, sum(observed_default) AS defaults,
           avg(pd) AS mean_pd, avg(observed_default) AS observed_default_rate,
           sum(ead_ntd) AS ead_ntd, sum(expected_loss_ntd) AS expected_loss_ntd
    FROM scored GROUP BY decile
)
SELECT
    decile,
    accounts,
    defaults,
    round(mean_pd, 4)                                                         AS mean_pd,
    round(observed_default_rate, 4)                                           AS observed_default_rate,
    round(observed_default_rate / (sum(defaults) OVER () / sum(accounts) OVER ()), 3) AS lift,
    round(sum(defaults) OVER (ORDER BY decile) / sum(defaults) OVER (), 4)    AS cumulative_capture,
    round(ead_ntd / 1e6, 2)                                                   AS ead_m_ntd,
    round(expected_loss_ntd / 1e6, 2)                                         AS expected_loss_m_ntd
FROM d
ORDER BY decile;

-- name: q06_calibration_by_decile
-- description: Within each model, do predicted PDs match observed default rates decile by decile (test split)?
WITH s AS (
    SELECT p.model_id, p.pd, f.observed_default,
           ntile(10) OVER (PARTITION BY p.model_id ORDER BY p.pd, p.account_id) AS decile
    FROM fact_model_predictions p
    JOIN fact_account_performance f USING (account_id)
    WHERE p.split = 'test' AND p.model_id <> 'dummy_raw'
), d AS (
    SELECT model_id, decile, count(*) AS n, avg(pd) AS mean_pd, avg(observed_default) AS observed_rate
    FROM s GROUP BY model_id, decile
)
SELECT
    model_id,
    decile,
    n,
    round(mean_pd, 4)                         AS mean_pd,
    round(observed_rate, 4)                   AS observed_default_rate,
    round(observed_rate - mean_pd, 4)         AS observed_minus_predicted,
    round(sum(n * abs(observed_rate - mean_pd)) OVER (PARTITION BY model_id)
          / sum(n) OVER (PARTITION BY model_id), 4) AS decile_ece
FROM d
ORDER BY model_id, decile;

-- name: q07_risk_band_concentration
-- description: How are accounts, exposure and expected loss distributed across PD bands (test portfolio, base assumptions)?
SELECT
    b.risk_band_id,
    b.label                                                       AS pd_band,
    count(e.account_id)                                           AS accounts,
    round(avg(e.pd_primary), 4)                                   AS mean_pd,
    round(sum(e.ead_ntd) / 1e6, 2)                                AS ead_m_ntd,
    round(sum(e.expected_loss_ntd) / 1e6, 2)                      AS expected_loss_m_ntd,
    round(sum(e.ead_ntd) / sum(sum(e.ead_ntd)) OVER (), 4)        AS share_of_ead,
    round(sum(e.expected_loss_ntd) / sum(sum(e.expected_loss_ntd)) OVER (), 4) AS share_of_expected_loss,
    round(sum(sum(e.expected_loss_ntd)) OVER (ORDER BY b.risk_band_id DESC)
          / sum(sum(e.expected_loss_ntd)) OVER (), 4)             AS cumulative_el_share_from_riskiest
FROM dim_risk_band b
LEFT JOIN fact_account_exposure e USING (risk_band_id)
GROUP BY b.risk_band_id, b.label
ORDER BY b.risk_band_id;

-- name: q08_exposure_concentration
-- description: How concentrated is exposure? Share of total EAD held by the largest accounts, and the Herfindahl index.
WITH r AS (
    SELECT ead_ntd,
           row_number() OVER (ORDER BY ead_ntd DESC, account_id) AS rnk,
           count(*) OVER ()                                      AS n,
           sum(ead_ntd) OVER ()                                  AS total
    FROM fact_account_exposure
)
SELECT
    round(sum(CASE WHEN rnk <= ceil(0.01 * n) THEN ead_ntd END) / max(total), 4) AS share_ead_top_1pct,
    round(sum(CASE WHEN rnk <= ceil(0.05 * n) THEN ead_ntd END) / max(total), 4) AS share_ead_top_5pct,
    round(sum(CASE WHEN rnk <= ceil(0.10 * n) THEN ead_ntd END) / max(total), 4) AS share_ead_top_10pct,
    sum(power(ead_ntd / total, 2))                                               AS ead_herfindahl,
    1 / sum(power(ead_ntd / total, 2))                                           AS effective_number_of_accounts
FROM r;

-- name: q09_model_comparison
-- description: Side-by-side validation and test metrics for the frozen models (conditional aggregation pivot).
SELECT
    m.model_id,
    m.family,
    m.is_primary,
    max(CASE WHEN x.split = 'validation' AND x.metric = 'roc_auc'  THEN x.value END) AS val_roc_auc,
    max(CASE WHEN x.split = 'test'       AND x.metric = 'roc_auc'  THEN x.value END) AS test_roc_auc,
    max(CASE WHEN x.split = 'test'       AND x.metric = 'roc_auc'  THEN x.ci_low END) AS test_roc_auc_ci_low,
    max(CASE WHEN x.split = 'test'       AND x.metric = 'roc_auc'  THEN x.ci_high END) AS test_roc_auc_ci_high,
    max(CASE WHEN x.split = 'test'       AND x.metric = 'average_precision' THEN x.value END) AS test_pr_auc,
    max(CASE WHEN x.split = 'validation' AND x.metric = 'log_loss' THEN x.value END) AS val_log_loss,
    max(CASE WHEN x.split = 'test'       AND x.metric = 'log_loss' THEN x.value END) AS test_log_loss,
    max(CASE WHEN x.split = 'test'       AND x.metric = 'brier'    THEN x.value END) AS test_brier,
    max(CASE WHEN x.split = 'test'       AND x.metric = 'calibration_slope' THEN x.value END) AS test_calibration_slope
FROM dim_model m
JOIN fact_model_metrics x USING (model_id)
GROUP BY m.model_id, m.family, m.is_primary
ORDER BY test_log_loss;

-- name: q10_exposure_weighted_pd
-- description: Simple mean PD versus exposure-weighted PD by model on the test portfolio. Are large exposures riskier?
SELECT
    p.model_id,
    round(avg(p.pd), 4)                                AS mean_pd,
    round(sum(p.pd * e.ead_ntd) / sum(e.ead_ntd), 4)   AS ead_weighted_pd,
    round(avg(f.observed_default), 4)                  AS observed_default_rate,
    round(sum(f.observed_default * e.ead_ntd) / sum(e.ead_ntd), 4) AS ead_weighted_observed_rate
FROM fact_model_predictions p
JOIN fact_account_exposure e USING (account_id)
JOIN fact_account_performance f USING (account_id)
WHERE p.split = 'test'
GROUP BY p.model_id
ORDER BY p.model_id;

-- name: q11_scenario_comparison
-- description: How do configured stress scenarios change mean loss and tail risk relative to the base scenario?
WITH wide AS (
    SELECT
        s.scenario_id,
        max(CASE WHEN r.metric = 'mean'   THEN r.value END) AS mean_loss,
        max(CASE WHEN r.metric = 'var_99' THEN r.value END) AS var_99,
        max(CASE WHEN r.metric = 'es_99'  THEN r.value END) AS es_99
    FROM dim_scenario s JOIN fact_scenario_results r USING (scenario_id)
    WHERE s.source LIKE 'configured%'
    GROUP BY s.scenario_id
)
SELECT
    w.scenario_id,
    s.odds_multiplier, s.lgd, s.rho,
    round(w.mean_loss / 1e6, 2)                           AS mean_loss_m_ntd,
    round(w.var_99 / 1e6, 2)                              AS var_99_m_ntd,
    round(w.es_99 / 1e6, 2)                               AS es_99_m_ntd,
    round((w.var_99 - w.mean_loss) / 1e6, 2)              AS unexpected_loss_99_m_ntd,
    round(w.var_99 / first_value(w.var_99) OVER (ORDER BY CASE WHEN w.scenario_id = 'base' THEN 0 ELSE 1 END) - 1, 4)
                                                          AS var_99_change_vs_base
FROM wide w JOIN dim_scenario s USING (scenario_id)
ORDER BY var_99_m_ntd;

-- name: q12_segment_tail_contribution
-- description: Which PD bands drive tail risk? Share of expected loss versus share of 99% ES (Euler allocation).
SELECT
    g.scenario_id,
    b.label                                                        AS pd_band,
    g.n_accounts,
    round(g.expected_loss_ntd / sum(g.expected_loss_ntd) OVER (PARTITION BY g.scenario_id), 4) AS share_of_expected_loss,
    round(g.es_99_contribution_ntd / sum(g.es_99_contribution_ntd) OVER (PARTITION BY g.scenario_id), 4) AS share_of_es_99,
    round(g.es_99_contribution_ntd / nullif(g.expected_loss_ntd, 0), 3) AS es_to_el_ratio
FROM fact_segment_risk g
JOIN dim_risk_band b USING (risk_band_id)
WHERE g.scenario_id IN ('baseline', 'independent_defaults', 'severe_adverse')
ORDER BY g.scenario_id, b.risk_band_id;

-- name: q13_data_quality_reconciliation
-- description: Do row counts, keys and totals reconcile across the warehouse tables?
SELECT 'dim_account rows' AS check_name, count(*)::DOUBLE AS value FROM dim_account
UNION ALL SELECT 'fact_account_performance rows', count(*) FROM fact_account_performance
UNION ALL SELECT 'accounts missing performance', count(*) FROM dim_account a
    LEFT JOIN fact_account_performance f USING (account_id) WHERE f.account_id IS NULL
UNION ALL SELECT 'test accounts', count(*) FROM dim_account WHERE split = 'test'
UNION ALL SELECT 'exposure rows', count(*) FROM fact_account_exposure
UNION ALL SELECT 'primary predictions on test', count(*) FROM fact_model_predictions p
    JOIN dim_model m USING (model_id) WHERE m.is_primary AND p.split = 'test'
UNION ALL SELECT 'max |pd_exposure - pd_prediction|', max(abs(e.pd_primary - p.pd))
    FROM fact_account_exposure e JOIN fact_model_predictions p USING (account_id)
    JOIN dim_model m USING (model_id) WHERE m.is_primary
UNION ALL SELECT 'total expected loss (NTD)', sum(expected_loss_ntd) FROM fact_account_exposure
UNION ALL SELECT 'max |EL - PD x LGD x EAD|', max(abs(expected_loss_ntd - pd_primary * lgd_assumed * ead_ntd))
    FROM fact_account_exposure;
