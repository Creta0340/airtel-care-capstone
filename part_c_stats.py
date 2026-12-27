"""Part C — Tasks 1 to 4: Descriptives, outliers, sampling, CLT, hypothesis tests, CIs, and error rates."""

import json
import os
import numpy as np
import pandas as pd
from scipy import stats


METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv")
    closed = tickets.dropna(subset=["resolution_hours"]).copy()
    vals = closed["resolution_hours"].to_numpy(dtype=float)
    n = len(vals)

    # Task 1: Descriptives and outliers
    mean_val = float(np.mean(vals))
    median_val = float(np.median(vals))
    std_sample = float(np.std(vals, ddof=1))
    std_pop = float(np.std(vals, ddof=0))
    skew_val = float(closed["resolution_hours"].skew())
    q1 = float(np.percentile(vals, 25))
    q3 = float(np.percentile(vals, 75))
    iqr = q3 - q1

    descriptives = [
        ("n", n),
        ("mean", round(mean_val, 4)),
        ("median", round(median_val, 4)),
        ("std_sample", round(std_sample, 4)),
        ("std_population", round(std_pop, 4)),
        ("skew", round(skew_val, 4)),
        ("q1", round(q1, 4)),
        ("q3", round(q3, 4)),
    ]
    pd.DataFrame(descriptives, columns=["metric", "value"]).to_csv("outputs/descriptives.csv", index=False)

    z_scores = np.abs((vals - mean_val) / std_pop)
    outliers = [
        ("IQR", 1.0, int(np.sum(vals > q3 + 1.0 * iqr))),
        ("IQR", 1.5, int(np.sum(vals > q3 + 1.5 * iqr))),
        ("IQR", 3.0, int(np.sum(vals > q3 + 3.0 * iqr))),
        ("z-score", 3.0, int(np.sum(z_scores > 3.0))),
    ]
    pd.DataFrame(outliers, columns=["method", "parameter", "count"]).to_csv("outputs/outliers.csv", index=False)

    # Task 2: Sampling and CLT
    pop_city_shares = closed["city"].value_counts(normalize=True)

    def eval_sample(name, sample_df):
        m_err = abs(float(sample_df["resolution_hours"].mean()) - mean_val)
        s_shares = sample_df["city"].value_counts(normalize=True).reindex(pop_city_shares.index, fill_value=0.0)
        tvd = 0.5 * float(np.abs(s_shares - pop_city_shares).sum())
        return {"method": name, "n": len(sample_df), "mean_error": round(m_err, 4), "city_tvd": round(tvd, 4)}

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = [
        eval_sample("srs", srs),
        eval_sample("stratified", stratified),
        eval_sample("convenience", convenience),
    ]
    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    rng_clt = np.random.default_rng(42)
    sample_means = np.array([rng_clt.choice(vals, size=50, replace=True).mean() for _ in range(500)])
    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = float(std_pop / np.sqrt(50))
    clt_out = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(skew_val, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_out, f, indent=2)

    # Task 3: Five hypothesis tests (alpha = 0.05)
    alpha = 0.05
    tests = []

    # T1: One-sample t-test vs 24 hours
    t1_stat = (mean_val - 24.0) / (std_sample / np.sqrt(n))
    t1_df = n - 1
    t1_p = float(2 * stats.t.sf(abs(t1_stat), df=t1_df))
    tests.append(("T1", "One-sample t-test: mean resolution time vs 24h", round(t1_stat, 4), t1_df, t1_p,
                  "reject_H0" if t1_p < alpha else "fail_to_reject_H0"))

    # T2: Two-sample weekday vs weekend (Welch SE with df = n1 + n2 - 2)
    dt = pd.to_datetime(closed["created_at"])
    weekday = closed.loc[dt.dt.dayofweek < 5, "resolution_hours"].to_numpy(dtype=float)
    weekend = closed.loc[dt.dt.dayofweek >= 5, "resolution_hours"].to_numpy(dtype=float)
    s1_sq = np.var(weekday, ddof=1)
    s2_sq = np.var(weekend, ddof=1)
    t2_stat = float((np.mean(weekday) - np.mean(weekend)) / np.sqrt(s1_sq / len(weekday) + s2_sq / len(weekend)))
    t2_df = len(weekday) + len(weekend) - 2
    t2_p = float(2 * stats.t.sf(abs(t2_stat), df=t2_df))
    tests.append(("T2", "Two-sample t-test: weekday vs weekend resolution time", round(t2_stat, 4), t2_df, t2_p,
                  "reject_H0" if t2_p < alpha else "fail_to_reject_H0"))

    # T3: Paired t-test on agents (hours_before - hours_after)
    agents = pd.read_csv("data/agents.csv")
    diffs = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    t3_stat = float(np.mean(diffs) / (np.std(diffs, ddof=1) / np.sqrt(len(diffs))))
    t3_df = len(diffs) - 1
    t3_p = float(2 * stats.t.sf(abs(t3_stat), df=t3_df))
    tests.append(("T3", "Paired t-test: agent hours before vs after training", round(t3_stat, 4), t3_df, t3_p,
                  "reject_H0" if t3_p < alpha else "fail_to_reject_H0"))

    # T4: One-way ANOVA across 4 metro cities
    metro_df = closed.loc[closed["city"].isin(METROS)]
    groups = [metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy(dtype=float) for c in METROS]
    f_stat, t4_p = stats.f_oneway(*groups)
    t4_df = len(METROS) - 1
    tests.append(("T4", "One-way ANOVA: resolution time across 4 metro cities", round(float(f_stat), 4), t4_df, float(t4_p),
                  "reject_H0" if t4_p < alpha else "fail_to_reject_H0"))

    # T5: Chi-square independence test (4 metro cities vs channel)
    ct = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2_stat, t5_p, t5_df, _ = stats.chi2_contingency(ct)
    tests.append(("T5", "Chi-square test: metro city vs support channel", round(float(chi2_stat), 4), int(t5_df), float(t5_p),
                  "reject_H0" if t5_p < alpha else "fail_to_reject_H0"))

    pd.DataFrame(tests, columns=["test_id", "description", "statistic", "df", "p_value", "decision"]).to_csv(
        "outputs/hypothesis_tests.csv", index=False
    )

    # Task 4: 95% confidence intervals for 4 metro cities
    ci_rows = []
    for city in METROS:
        g = metro_df.loc[metro_df["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        gn = len(g)
        gm = float(np.mean(g))
        gs = float(np.std(g, ddof=1))
        t_crit = float(stats.t.ppf(0.975, df=gn - 1))
        margin = t_crit * gs / np.sqrt(gn)
        ci_rows.append({
            "city": city,
            "n": gn,
            "mean": round(gm, 4),
            "ci_low": round(gm - margin, 4),
            "ci_high": round(gm + margin, 4),
        })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    # Task 4: Simulated Type I error and power
    err_rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        shifted = vals - mean_val + true_mean
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        rejections = 0
        for _ in range(2000):
            s = rng.choice(shifted, size=sample_size, replace=True)
            t_val = (s.mean() - 24.0) / (s.std(ddof=1) / np.sqrt(sample_size))
            if abs(t_val) > t_crit:
                rejections += 1
        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rejections / 2000.0, 4),
        })
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)
    print("Part C stats complete.")


if __name__ == "__main__":
    main()