"""Part C — Task 5: Chart-drawing functions checked by unit tests (no files saved)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets.dropna(subset=["resolution_hours"])
    means = (
        closed.loc[closed["city"].isin(METROS)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METROS)
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="#1f77b4")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution hours")
    ax.set_title(
        f"Hyderabad averages {means['Hyderabad']:.1f}h vs Bengaluru's {means['Bengaluru']:.1f}h"
    )
    return fig


def chart_resolution_hist(tickets):
    vals = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=30, color="#2ca02c", edgecolor="white")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Ticket count")
    ax.set_title(
        f"Closed ticket resolution is right-skewed (median {vals.median():.1f}h, mean {vals.mean():.1f}h)"
    )
    return fig


def chart_corr_heatmap(features):
    num_df = features.select_dtypes(include="number").drop(columns=["retention_offer_declined"], errors="ignore")
    corr = num_df.corr()
    churn_corr = corr["churned"].drop("churned")
    top_feat = churn_corr.abs().idxmax()
    top_val = churn_corr[top_feat]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title(f"Feature correlations: {top_feat} correlates {top_val:.2f} with churn")
    return fig