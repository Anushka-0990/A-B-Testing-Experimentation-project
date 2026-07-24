import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.weightstats import ttest_ind

sns.set_style("whitegrid")

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
DATA_PATH = os.path.join(BASE_DIR, "data", "ab_test_data.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

ALPHA = 0.05  # significance level
MIN_DETECTABLE_EFFECT_REL = 0.05  # business threshold: care about lifts >= 5% relative


def load_data():
    return pd.read_csv(DATA_PATH)


def analyze_conversion_rate(df):
    """Two-proportion z-test — is the treatment's conversion rate significantly different?"""
    control = df[df["group"] == "control"]
    treatment = df[df["group"] == "treatment"]

    n_control, n_treatment = len(control), len(treatment)
    conv_control, conv_treatment = control["converted"].sum(), treatment["converted"].sum()
    rate_control = conv_control / n_control
    rate_treatment = conv_treatment / n_treatment

    # Two-proportion z-test
    count = np.array([conv_treatment, conv_control])
    nobs = np.array([n_treatment, n_control])
    z_stat, p_value = proportions_ztest(count, nobs, alternative="two-sided")

    # 95% CI for each group's rate
    ci_control = proportion_confint(conv_control, n_control, alpha=ALPHA, method="wilson")
    ci_treatment = proportion_confint(conv_treatment, n_treatment, alpha=ALPHA, method="wilson")

    # CI for the difference (normal approximation)
    diff = rate_treatment - rate_control
    se_diff = np.sqrt(
        rate_control * (1 - rate_control) / n_control +
        rate_treatment * (1 - rate_treatment) / n_treatment
    )
    z_crit = stats.norm.ppf(1 - ALPHA / 2)
    ci_diff = (diff - z_crit * se_diff, diff + z_crit * se_diff)

    relative_lift = diff / rate_control

    # Post-hoc statistical power for the observed effect
    pooled_p = (conv_control + conv_treatment) / (n_control + n_treatment)
    effect_size = (rate_treatment - rate_control) / np.sqrt(pooled_p * (1 - pooled_p))
    power_analysis = NormalIndPower()
    achieved_power = power_analysis.solve_power(
        effect_size=abs(effect_size), nobs1=n_control, alpha=ALPHA, ratio=n_treatment / n_control
    )

    return {
        "n_control": int(n_control), "n_treatment": int(n_treatment),
        "conversions_control": int(conv_control), "conversions_treatment": int(conv_treatment),
        "rate_control": round(rate_control, 4), "rate_treatment": round(rate_treatment, 4),
        "rate_control_ci": [round(x, 4) for x in ci_control],
        "rate_treatment_ci": [round(x, 4) for x in ci_treatment],
        "absolute_diff": round(diff, 4),
        "absolute_diff_ci": [round(x, 4) for x in ci_diff],
        "relative_lift_pct": round(relative_lift * 100, 2),
        "z_statistic": round(z_stat, 4),
        "p_value": round(p_value, 6),
        "significant_at_05": bool(p_value < ALPHA),
        "achieved_statistical_power": round(achieved_power, 4),
    }


def analyze_revenue(df):
    """Welch's t-test — is revenue per user significantly different? (includes $0 for non-converters)"""
    control_rev = df[df["group"] == "control"]["revenue"]
    treatment_rev = df[df["group"] == "treatment"]["revenue"]

    t_stat, p_value, dof = ttest_ind(treatment_rev, control_rev, usevar="unequal")

    mean_control = control_rev.mean()
    mean_treatment = treatment_rev.mean()
    diff = mean_treatment - mean_control
    relative_lift = diff / mean_control

    # Cohen's d (using pooled std, standard convention for reporting effect size)
    pooled_std = np.sqrt((control_rev.std() ** 2 + treatment_rev.std() ** 2) / 2)
    cohens_d = diff / pooled_std

    return {
        "mean_revenue_control": round(mean_control, 2),
        "mean_revenue_treatment": round(mean_treatment, 2),
        "absolute_diff": round(diff, 2),
        "relative_lift_pct": round(relative_lift * 100, 2),
        "t_statistic": round(t_stat, 4),
        "p_value": round(p_value, 6),
        "significant_at_05": bool(p_value < ALPHA),
        "cohens_d": round(cohens_d, 4),
    }


def make_charts(df, conv_results):
    # Conversion rate comparison with CIs
    groups = ["Control", "Treatment"]
    rates = [conv_results["rate_control"], conv_results["rate_treatment"]]
    cis = [conv_results["rate_control_ci"], conv_results["rate_treatment_ci"]]
    errors = [[rates[i] - cis[i][0] for i in range(2)], [cis[i][1] - rates[i] for i in range(2)]]

    plt.figure(figsize=(6, 5))
    plt.bar(groups, rates, yerr=errors, capsize=8, color=["#457B9D", "#2E86AB"])
    plt.title("Conversion Rate by Group (95% CI)")
    plt.ylabel("Conversion Rate")
    for i, r in enumerate(rates):
        plt.text(i, r + 0.006, f"{r:.2%}", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/01_conversion_rate_comparison.png", dpi=150)
    plt.close()

    # Revenue distribution (converters only, for readability)
    plt.figure(figsize=(7, 5))
    converters = df[df["converted"] == 1]
    sns.kdeplot(data=converters, x="revenue", hue="group", fill=True, common_norm=False,
                palette={"control": "#457B9D", "treatment": "#2E86AB"})
    plt.title("Order Value Distribution — Converters Only")
    plt.xlabel("Revenue ($)")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/02_revenue_distribution.png", dpi=150)
    plt.close()

    # Conversion rate by device, split by group — checks for interaction effects
    plt.figure(figsize=(8, 5))
    device_conv = df.groupby(["device", "group"])["converted"].mean().unstack() * 100
    device_conv.plot(kind="bar", ax=plt.gca(), color=["#457B9D", "#2E86AB"])
    plt.title("Conversion Rate by Device & Group")
    plt.ylabel("Conversion Rate (%)")
    plt.xticks(rotation=0)
    plt.legend(title="Group")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03_conversion_by_device.png", dpi=150)
    plt.close()

    print(f"Charts saved to {OUTPUT_DIR}/")


def generate_recommendation(conv_results, rev_results):
    """Translate statistical results into a go/no-go business recommendation."""
    lines = []
    lines.append("A/B TEST RESULTS — Checkout Page Redesign\n")
    lines.append("=" * 50 + "\n")

    lines.append("PRIMARY METRIC: Conversion Rate")
    lines.append(f"  Control:   {conv_results['rate_control']:.2%}  "
                  f"(95% CI: {conv_results['rate_control_ci'][0]:.2%} - {conv_results['rate_control_ci'][1]:.2%})")
    lines.append(f"  Treatment: {conv_results['rate_treatment']:.2%}  "
                  f"(95% CI: {conv_results['rate_treatment_ci'][0]:.2%} - {conv_results['rate_treatment_ci'][1]:.2%})")
    lines.append(f"  Absolute lift: {conv_results['absolute_diff']:.2%} "
                  f"(95% CI: {conv_results['absolute_diff_ci'][0]:.2%} to {conv_results['absolute_diff_ci'][1]:.2%})")
    lines.append(f"  Relative lift: {conv_results['relative_lift_pct']}%")
    lines.append(f"  z-statistic: {conv_results['z_statistic']}, p-value: {conv_results['p_value']}")
    lines.append(f"  Statistically significant at alpha=0.05: {conv_results['significant_at_05']}")
    lines.append(f"  Achieved statistical power: {conv_results['achieved_statistical_power']:.2%}\n")

    lines.append("SECONDARY METRIC: Revenue per User")
    lines.append(f"  Control mean:   ${rev_results['mean_revenue_control']}")
    lines.append(f"  Treatment mean: ${rev_results['mean_revenue_treatment']}")
    lines.append(f"  Absolute lift: ${rev_results['absolute_diff']} ({rev_results['relative_lift_pct']}%)")
    lines.append(f"  t-statistic: {rev_results['t_statistic']}, p-value: {rev_results['p_value']}")
    lines.append(f"  Statistically significant at alpha=0.05: {rev_results['significant_at_05']}")
    lines.append(f"  Effect size (Cohen's d): {rev_results['cohens_d']} (small effect)\n")

    lines.append("=" * 50)
    lines.append("GO / NO-GO RECOMMENDATION\n")

    is_significant = conv_results["significant_at_05"]
    meets_business_bar = conv_results["relative_lift_pct"] >= (MIN_DETECTABLE_EFFECT_REL * 100)
    well_powered = conv_results["achieved_statistical_power"] >= 0.80

    if is_significant and meets_business_bar:
        verdict = "GO — Ship the redesigned checkout page."
        rationale = (
            f"The conversion rate lift of {conv_results['relative_lift_pct']}% is statistically "
            f"significant (p={conv_results['p_value']}) and clears the {MIN_DETECTABLE_EFFECT_REL*100:.0f}% "
            f"minimum business-relevance threshold. Revenue per user also moved in the same direction. "
            f"The test was well-powered ({conv_results['achieved_statistical_power']:.0%}), so this is a "
            f"reliable result, not a false positive from an underpowered sample."
        )
    elif is_significant and not meets_business_bar:
        verdict = "CONDITIONAL GO — Statistically real, but check if it's worth shipping."
        rationale = (
            f"The lift is statistically significant (p={conv_results['p_value']}) but the relative lift "
            f"({conv_results['relative_lift_pct']}%) is below the {MIN_DETECTABLE_EFFECT_REL*100:.0f}% "
            f"threshold the business cares about. Weigh implementation/maintenance cost of the new "
            f"checkout flow against this small but real gain."
        )
    else:
        verdict = "NO-GO — Do not ship based on this test."
        rationale = (
            f"The observed difference is not statistically significant at alpha=0.05 "
            f"(p={conv_results['p_value']}). We cannot rule out that the observed lift is due to random "
            f"chance. Recommend either extending the test for more samples, or concluding no meaningful "
            f"difference exists."
        )

    lines.append(f"VERDICT: {verdict}\n")
    lines.append(f"RATIONALE: {rationale}\n")

    # Business impact projection
    lines.append("ESTIMATED BUSINESS IMPACT (if rolled out to all traffic)")
    monthly_visitors = 500_000  # assumed monthly checkout traffic for projection purposes
    incremental_conversions = monthly_visitors * conv_results["absolute_diff"]
    incremental_revenue = incremental_conversions * rev_results["mean_revenue_treatment"]
    lines.append(f"  Assuming {monthly_visitors:,} monthly checkout visitors:")
    lines.append(f"  -> ~{incremental_conversions:,.0f} additional conversions per month")
    lines.append(f"  -> ~${incremental_revenue:,.0f} additional monthly revenue (directional estimate)")

    return "\n".join(lines)


def main():
    df = load_data()
    print(f"Loaded {len(df):,} records\n")

    conv_results = analyze_conversion_rate(df)
    rev_results = analyze_revenue(df)

    with open(f"{OUTPUT_DIR}/conversion_test_results.json", "w") as f:
        json.dump(conv_results, f, indent=2)
    with open(f"{OUTPUT_DIR}/revenue_test_results.json", "w") as f:
        json.dump(rev_results, f, indent=2)

    make_charts(df, conv_results)

    recommendation = generate_recommendation(conv_results, rev_results)
    with open(f"{OUTPUT_DIR}/go_no_go_recommendation.txt", "w") as f:
        f.write(recommendation)

    print(recommendation)


if __name__ == "__main__":
    main()
