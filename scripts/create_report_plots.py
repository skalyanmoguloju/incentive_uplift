from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVALUATION_DIR = (
    PROJECT_ROOT
    / "results"
    / "evaluation"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "reports"
    / "figures"
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TREATMENT_LABELS = {
    0: "Control / No offer",
    1: "BOGO",
    2: "Discount",
    3: "Informational",
}


# --------------------------------------------------
# 1. Factual model metrics
# --------------------------------------------------

metrics = pd.read_csv(
    EVALUATION_DIR
    / "model_metrics.csv"
)

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 5)
)

metrics.plot.bar(
    x="model",
    y="accuracy",
    ax=axes[0],
    legend=False,
    color="steelblue"
)

axes[0].set_title(
    "Accuracy by Model"
)
axes[0].set_ylabel(
    "Accuracy"
)
axes[0].set_xlabel("")
axes[0].tick_params(
    axis="x",
    rotation=45
)

metrics.plot.bar(
    x="model",
    y="roc_auc",
    ax=axes[1],
    legend=False,
    color="darkorange"
)

axes[1].set_title(
    "ROC-AUC by Model"
)
axes[1].set_ylabel(
    "ROC-AUC"
)
axes[1].set_xlabel("")
axes[1].tick_params(
    axis="x",
    rotation=45
)

metrics.plot.bar(
    x="model",
    y="log_loss",
    ax=axes[2],
    legend=False,
    color="seagreen"
)

axes[2].set_title(
    "Log Loss by Model"
)
axes[2].set_ylabel(
    "Log loss"
)
axes[2].set_xlabel("")
axes[2].tick_params(
    axis="x",
    rotation=45
)

fig.suptitle(
    "Factual Model Performance Comparison"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR
    / "model_metrics.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Saved:",
    FIGURES_DIR
    / "model_metrics.png"
)


# --------------------------------------------------
# 2. Uplift at 10 percent
# --------------------------------------------------

uplift_at_10 = pd.read_csv(
    EVALUATION_DIR
    / "uplift_at_10_percent.csv"
)

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 5),
    sharey=True
)

treatments = sorted(
    uplift_at_10["treatment"].unique()
)

for axis, treatment in zip(
    axes,
    treatments
):
    treatment_data = (
        uplift_at_10[
            uplift_at_10["treatment"] == treatment
        ]
    )

    treatment_data.plot.bar(
        x="model",
        y="uplift_at_k",
        ax=axis,
        legend=False,
        color="mediumpurple"
    )

    axis.set_title(
        TREATMENT_LABELS.get(
            treatment,
            f"Treatment {treatment}"
        )
    )

    axis.set_xlabel("")
    axis.set_ylabel(
        "Uplift at 10%"
    )

    axis.tick_params(
        axis="x",
        rotation=45
    )

fig.suptitle(
    "Uplift at the Top 10% of Customers"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR
    / "uplift_at_10_percent.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Saved:",
    FIGURES_DIR
    / "uplift_at_10_percent.png"
)


# --------------------------------------------------
# 3. AUUC and Qini
# --------------------------------------------------

auuc_qini = pd.read_csv(
    EVALUATION_DIR
    / "auuc_qini_summary.csv"
)

auuc_table = (
    auuc_qini
    .pivot(
        index="treatment",
        columns="model",
        values="auuc"
    )
)

auuc_table.index = (
    auuc_table.index
    .map(TREATMENT_LABELS)
)

qini_table = (
    auuc_qini
    .pivot(
        index="treatment",
        columns="model",
        values="qini"
    )
)

qini_table.index = (
    qini_table.index
    .map(TREATMENT_LABELS)
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

auuc_table.plot(
    kind="bar",
    ax=axes[0]
)

axes[0].set_title(
    "AUUC by Treatment"
)
axes[0].set_xlabel(
    "Treatment"
)
axes[0].set_ylabel(
    "AUUC"
)
axes[0].tick_params(
    axis="x",
    rotation=0
)

qini_table.plot(
    kind="bar",
    ax=axes[1]
)

axes[1].set_title(
    "Qini by Treatment"
)
axes[1].set_xlabel(
    "Treatment"
)
axes[1].set_ylabel(
    "Qini"
)
axes[1].tick_params(
    axis="x",
    rotation=0
)

fig.suptitle(
    "AUUC and Qini Comparison"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR
    / "auuc_qini_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Saved:",
    FIGURES_DIR
    / "auuc_qini_comparison.png"
)


# --------------------------------------------------
# 4. Treatment recommendation distribution
# --------------------------------------------------

recommendations = pd.read_csv(
    EVALUATION_DIR
    / "uplift_summary.csv"
)

recommendation_counts = (
    recommendations
    .pivot(
        index="model",
        columns="recommended_treatment",
        values="customers"
    )
    .fillna(0)
)

recommendation_counts = (
    recommendation_counts
    .rename(
        columns=TREATMENT_LABELS
    )
)

fig, axis = plt.subplots(
    figsize=(10, 6)
)

recommendation_counts.plot(
    kind="bar",
    stacked=True,
    ax=axis
)

axis.set_title(
    "Treatment Recommendation Distribution"
)

axis.set_xlabel(
    "Model"
)

axis.set_ylabel(
    "Number of customers"
)

axis.tick_params(
    axis="x",
    rotation=45
)

axis.legend(
    title="Recommended treatment"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR
    / "treatment_recommendations.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Saved:",
    FIGURES_DIR
    / "treatment_recommendations.png"
)


# --------------------------------------------------
# 5. Cumulative gain curves
# --------------------------------------------------

uplift_curves = pd.read_csv(
    EVALUATION_DIR
    / "uplift_curves.csv"
)

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18, 5)
)

treatments = sorted(
    uplift_curves["treatment"].unique()
)

for axis, treatment in zip(
    axes,
    treatments
):
    treatment_data = (
        uplift_curves[
            uplift_curves["treatment"] == treatment
        ]
    )

    models = (
        treatment_data["model"]
        .unique()
    )

    for model_name in models:
        model_data = (
            treatment_data[
                treatment_data["model"] == model_name
            ]
            .sort_values(
                "target_fraction"
            )
        )

        axis.plot(
            model_data["target_fraction"],
            model_data["cumulative_gain"],
            label=model_name
        )

    axis.set_title(
        TREATMENT_LABELS.get(
            treatment,
            f"Treatment {treatment}"
        )
    )

    axis.set_xlabel(
        "Target fraction"
    )

    axis.set_ylabel(
        "Cumulative gain"
    )

    axis.legend()

fig.suptitle(
    "Cumulative Gain Curves by Treatment"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR
    / "uplift_curves.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Saved:",
    FIGURES_DIR
    / "uplift_curves.png"
)

# --------------------------------------------------
# 6. Business utility comparison
# --------------------------------------------------

utility = pd.read_csv(
    EVALUATION_DIR
    / "utility_summary.csv"
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

utility.plot.bar(
    x="model",
    y="expected_net_profit",
    ax=axes[0],
    legend=False,
    color="darkcyan"
)

axes[0].axhline(
    0,
    color="black",
    linewidth=1
)

axes[0].set_title(
    "Expected Net Profit"
)

axes[0].set_xlabel(
    "Model"
)

axes[0].set_ylabel(
    "Expected net profit"
)

axes[0].tick_params(
    axis="x",
    rotation=45
)

utility.plot.bar(
    x="model",
    y="roi",
    ax=axes[1],
    legend=False,
    color="indianred"
)

axes[1].axhline(
    0,
    color="black",
    linewidth=1
)

axes[1].set_title(
    "Expected ROI"
)

axes[1].set_xlabel(
    "Model"
)

axes[1].set_ylabel(
    "ROI"
)

axes[1].tick_params(
    axis="x",
    rotation=45
)

fig.suptitle(
    "Business Utility Comparison"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR
    / "utility_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Saved:",
    FIGURES_DIR
    / "utility_comparison.png"
)

# --------------------------------------------------
# 7. Utility sensitivity heatmap
# --------------------------------------------------

sensitivity = pd.read_csv(
    EVALUATION_DIR
    / "utility_sensitivity.csv"
)

models = (
    sensitivity["model"]
    .unique()
)

fig, axes = plt.subplots(
    1,
    len(models),
    figsize=(18, 5),
    sharey=True
)

for axis, model_name in zip(
    axes,
    models
):
    model_data = (
        sensitivity[
            sensitivity["model"] == model_name
        ]
    )

    profit_matrix = (
        model_data
        .pivot(
            index="profit_margin",
            columns="value_per_conversion",
            values="expected_net_profit"
        )
        .sort_index()
    )

    minimum_value = (
        profit_matrix.min().min()
    )

    maximum_value = (
        profit_matrix.max().max()
    )

    color_limit = max(
        abs(minimum_value),
        abs(maximum_value)
    )

    image = axis.imshow(
        profit_matrix.to_numpy(),
        cmap="RdYlGn",
        aspect="auto",
        vmin=-color_limit,
        vmax=color_limit
    )

    axis.set_title(
        model_name
    )

    axis.set_xlabel(
        "Value per conversion"
    )

    axis.set_xticks(
        range(
            len(profit_matrix.columns)
        )
    )

    axis.set_xticklabels(
        [
            f"${value:.0f}"
            for value in profit_matrix.columns
        ]
    )

    axis.set_yticks(
        range(
            len(profit_matrix.index)
        )
    )

    axis.set_yticklabels(
        [
            f"{margin:.0%}"
            for margin in profit_matrix.index
        ]
    )

    axis.set_ylabel(
        "Profit margin"
    )

    for row_index in range(
        len(profit_matrix.index)
    ):
        for column_index in range(
            len(profit_matrix.columns)
        ):
            value = profit_matrix.iloc[
                row_index,
                column_index
            ]

            axis.text(
                column_index,
                row_index,
                f"${value:,.0f}",
                ha="center",
                va="center"
            )

fig.suptitle(
    "Expected Net Profit Sensitivity"
)

fig.subplots_adjust(
    left=0.06,
    right=0.88,
    bottom=0.15,
    top=0.82,
    wspace=0.28
)

fig.colorbar(
    image,
    ax=axes.ravel().tolist(),
    label="Expected net profit",
    fraction=0.025,
    pad=0.03
)

fig.savefig(
    FIGURES_DIR
    / "utility_sensitivity.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "Saved:",
    FIGURES_DIR
    / "utility_sensitivity.png"
)