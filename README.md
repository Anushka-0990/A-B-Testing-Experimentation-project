# A/B Testing & Experimentation — Checkout Page Redesign

Full statistical analysis of a product experiment, from hypothesis test to a
defensible **go / no-go business recommendation** — the kind of analysis
analytics consulting teams (Tredence, Fractal, Tiger Analytics, Mu Sigma)
run constantly to validate whether a product/marketing change actually
moved the needle, or just looks like it did.

---

## 1. Business Problem

An e-commerce company redesigned its checkout page and ran an A/B test to
see if it increases purchase conversion rate. Before rolling the redesign
out to 100% of traffic, the team needs a statistically defensible answer:
**did this actually work, or could the observed difference be random
noise?**

## 2. About the Dataset

⚠️ **This uses a simulated dataset, not scraped data** — real user-level
A/B test data typically requires Kaggle authentication or an internal
company data warehouse, neither of which was accessible in this
environment. Instead, `src/generate_data.py` generates a **realistic,
seeded, user-level dataset** (40,000 sessions) with:
- A modest, realistic effect size (not an exaggerated "obviously wins" gap)
- Multiple correlated fields (device, traffic source, time on page) so the
  analysis isn't trivial
- A fixed random seed, so results are fully reproducible

This is a legitimate and common approach for experimentation portfolio
projects — it demonstrates the statistical methodology cleanly, without
depending on messy or restricted real-world data. If you want to swap in a
real dataset later (e.g. Kaggle's "Marketing A/B Testing" dataset), the
analysis script works on any CSV with `group`, `converted`, and `revenue`
columns.

## 3. Experiment Design

| | Control | Treatment |
|---|---|---|
| Checkout page | Existing flow | Redesigned flow |
| Sample size | 20,000 users | 20,000 users |
| Primary metric | Conversion rate | Conversion rate |
| Secondary metric | Revenue per user | Revenue per user |

## 4. Statistical Methods Used

- **Two-proportion z-test** — tests whether conversion rates differ between
  groups (`statsmodels.stats.proportion.proportions_ztest`)
- **Wilson score confidence intervals** — more accurate than the normal
  approximation for proportions, especially near 0 or 1
- **Welch's t-test** — tests the revenue difference without assuming equal
  variances between groups (a safer default than Student's t-test)
- **Cohen's d** — standardized effect size for the revenue result
- **Post-hoc statistical power** — checks whether the sample size was large
  enough to reliably detect the observed effect (avoids the common mistake
  of trusting a significant result from an underpowered test)
- **Segment-level interaction check** — verifies the effect isn't an
  artifact of one device type dominating the result

## 5. Results

### Primary Metric: Conversion Rate

| | Control | Treatment |
|---|---|---|
| Conversion rate | 12.04% | 13.47% |
| 95% CI | 11.60% – 12.50% | 13.00% – 13.95% |

- **Absolute lift:** 1.42 percentage points (95% CI: 0.77% to 2.08%)
- **Relative lift:** +11.83%
- **z-statistic:** 4.27, **p-value:** 0.000019
- **Statistically significant at α=0.05:** ✅ Yes
- **Achieved statistical power:** 98.96% (well-powered — this is a reliable result)

![Conversion Rate Comparison](outputs/01_conversion_rate_comparison.png)

### Secondary Metric: Revenue per User

| | Control | Treatment |
|---|---|---|
| Mean revenue/user | $8.90 | $10.48 |

- **Absolute lift:** $1.57 (+17.69%)
- **t-statistic:** 5.55, **p-value:** <0.0001
- **Statistically significant:** ✅ Yes
- **Effect size (Cohen's d):** 0.056 (small — expected, since revenue includes many $0s from non-converters)

![Revenue Distribution](outputs/02_revenue_distribution.png)

### Segment Check: Device Type

![Conversion by Device](outputs/03_conversion_by_device.png)

The lift holds directionally across mobile, desktop, and tablet — not
concentrated in a single segment, which strengthens confidence in the result.

## 6. Go / No-Go Recommendation

> **VERDICT: GO — Ship the redesigned checkout page.**
>
> The conversion rate lift (+11.83% relative) is statistically significant
> (p=0.000019) and clears the business's minimum relevance threshold of a
> 5% relative lift. The test was well-powered (98.96%), so this is not a
> false positive from an underpowered sample. Revenue per user moved in the
> same direction, reinforcing the primary result.
>
> **Estimated impact** (assuming 500,000 monthly checkout visitors):
> ~7,100 additional conversions/month, ~$74,000 additional monthly revenue.

Full write-up: [`outputs/go_no_go_recommendation.txt`](outputs/go_no_go_recommendation.txt)

## 7. Project Structure

```
ab-testing-project/
├── data/
│   └── ab_test_data.csv         # generated dataset (40,000 rows)
├── src/
│   ├── generate_data.py          # simulates the experiment dataset
│   └── analyze_ab_test.py        # full statistical analysis + recommendation
├── notebooks/
│   └── ab_test_analysis.ipynb    # narrative walkthrough, pre-executed
├── outputs/                      # charts, JSON results, recommendation (generated)
├── requirements.txt
└── README.md
```

## 8. How to Run

```bash
pip install -r requirements.txt

python src/generate_data.py       # generates data/ab_test_data.csv
python src/analyze_ab_test.py     # runs all statistical tests, saves outputs/
```

Or open `notebooks/ab_test_analysis.ipynb` for the narrative version with
inline charts.

## 9. Interview Talking Points

Be ready to explain, not just recite:
- **Why a z-test for conversion rate but a t-test for revenue?** Conversion
  is binary (proportions), revenue is continuous — different data types
  need different tests.
- **Why check statistical power after the fact?** A significant p-value
  from a tiny, underpowered sample is unreliable; power tells you whether
  the sample size was actually large enough to trust the result.
- **Why set a minimum business-relevant lift threshold (5%) instead of just
  using p<0.05?** Statistical significance isn't the same as business
  significance — with enough sample size, even a trivial 0.1% lift can be
  "significant." The go/no-go call should weigh both.
- **Why check the device-level breakdown?** To rule out Simpson's paradox —
  an overall lift that's actually being driven entirely by one segment
  while another segment is flat or negative.

## 10. Tech Stack

Python · Pandas · NumPy · SciPy · statsmodels · Matplotlib · Seaborn

## 11. Author

Anushka Singh — B.Tech CSE (Data Science), SRM Institute of Science and Technology
