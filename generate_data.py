import numpy as np
import pandas as pd
import os

np.random.seed(42)

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ab_test_data.csv")

N_CONTROL = 20000
N_TREATMENT = 20000

# True underlying rates (unknown to the "analyst" in a real experiment —
# set here so the simulation is realistic and reproducible)
CONTROL_CONVERSION_RATE = 0.120     # 12.0% baseline conversion
TREATMENT_CONVERSION_RATE = 0.135   # 13.5% — a realistic ~12.5% relative lift

CONTROL_AOV_MEAN = 74.0     # average order value, log-normal, for converters only
TREATMENT_AOV_MEAN = 77.5   # slightly higher AOV in treatment
AOV_SIGMA = 0.45            # log-normal shape parameter (controls spread/skew)


def generate_group(n, group_name, conversion_rate, aov_mean, start_id):
    user_ids = np.arange(start_id, start_id + n)

    device = np.random.choice(["mobile", "desktop", "tablet"], size=n, p=[0.58, 0.35, 0.07])
    traffic_source = np.random.choice(
        ["organic", "paid_search", "email", "social", "direct"],
        size=n, p=[0.35, 0.25, 0.15, 0.15, 0.10]
    )

    converted = np.random.binomial(1, conversion_rate, size=n)

    # Revenue: log-normal for converters, 0 for non-converters
    mu = np.log(aov_mean) - (AOV_SIGMA ** 2) / 2  # so mean of lognormal == aov_mean
    revenue = np.where(
        converted == 1,
        np.round(np.random.lognormal(mean=mu, sigma=AOV_SIGMA, size=n), 2),
        0.0
    )

    time_on_page_sec = np.round(np.random.gamma(shape=2.2, scale=35, size=n), 1)

    df = pd.DataFrame({
        "user_id": user_ids,
        "group": group_name,
        "device": device,
        "traffic_source": traffic_source,
        "time_on_checkout_page_sec": time_on_page_sec,
        "converted": converted,
        "revenue": revenue,
    })
    return df


def main():
    control_df = generate_group(N_CONTROL, "control", CONTROL_CONVERSION_RATE, CONTROL_AOV_MEAN, start_id=100000)
    treatment_df = generate_group(N_TREATMENT, "treatment", TREATMENT_CONVERSION_RATE, TREATMENT_AOV_MEAN, start_id=200000)

    df = pd.concat([control_df, treatment_df], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Generated {len(df):,} user records -> {OUTPUT_PATH}")
    print(f"\nControl:   n={N_CONTROL:,}, actual conversion rate = {control_df['converted'].mean():.4f}")
    print(f"Treatment: n={N_TREATMENT:,}, actual conversion rate = {treatment_df['converted'].mean():.4f}")


if __name__ == "__main__":
    main()
