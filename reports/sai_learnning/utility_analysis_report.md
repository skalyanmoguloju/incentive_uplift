# Utility and ROI Analysis Report

## Purpose

This analysis converts each model's treatment recommendations into estimated business value. It compares the expected incremental conversions against incentive costs and estimated profit.

These are model-based business estimates, not observed realized revenue. The calculation uses the assumptions below.

## Assumptions

| Assumption | Value |
|---|---:|
| Value per incremental conversion | $20.00 |
| Profit margin | 30% |
| Profit per incremental conversion | $6.00 |
| Treatment 0 cost | $0.00 |
| Treatment 1 / BOGO cost proxy | $7.50 |
| Treatment 2 / discount cost proxy | $3.00 |
| Treatment 3 / informational cost | $0.00 |

The BOGO and discount costs are the average `reward` values for those offer types in the portfolio. Informational treatment has no reward cost.

## Overall utility summary

| Model | Customers | Expected incremental conversions | Incentive cost | Expected incremental revenue | Expected net profit | ROI |
|---|---:|---:|---:|---:|---:|---:|
| T-Learner | 1,986 | 467.50 | $9,768.00 | $9,350.04 | -$6,962.99 | -0.713 |
| Neural | 1,986 | 566.23 | $14,782.50 | $11,324.60 | -$11,385.12 | -0.770 |
| Neural weighted | 1,986 | 532.83 | $13,453.50 | $10,656.70 | -$10,256.49 | -0.762 |

## Interpretation

The T-Learner has the best expected business result among the three policies because it produces the least-negative net profit and the least-negative ROI. The neural models predict more incremental conversions, but they recommend the costly BOGO treatment for more customers, so the additional expected revenue does not cover the incentive cost under the current assumptions.

The neural model is therefore not the best model for this business objective, even though it can be competitive on some statistical uplift metrics. Model selection should consider both uplift quality and expected business utility.

## Utility by recommended treatment

| Model | Treatment | Customers | Expected incremental conversions | Incentive cost | Expected revenue | Expected net profit | ROI |
|---|---:|---:|---:|---:|---:|---:|---:|
| T-Learner | 1 | 1,234 | 323.72 | $9,255.00 | $6,474.33 | -$7,312.70 | -0.790 |
| T-Learner | 2 | 171 | 23.96 | $513.00 | $479.12 | -$369.27 | -0.720 |
| T-Learner | 3 | 581 | 119.83 | $0.00 | $2,396.59 | $718.98 | N/A |
| Neural | 1 | 1,971 | 564.52 | $14,782.50 | $11,290.40 | -$11,395.38 | -0.771 |
| Neural | 3 | 15 | 1.71 | $0.00 | $34.20 | $10.26 | N/A |
| Neural weighted | 1 | 1,733 | 503.20 | $12,997.50 | $10,063.95 | -$9,978.32 | -0.768 |
| Neural weighted | 2 | 152 | 14.34 | $456.00 | $286.87 | -$369.94 | -0.811 |
| Neural weighted | 3 | 101 | 15.29 | $0.00 | $305.88 | $91.76 | N/A |

`N/A` ROI means the treatment has zero incentive cost, so dividing by cost is not meaningful. The positive net profit for treatment 3 comes from expected incremental conversions without an assigned incentive cost.

## Recommendation

Use the T-Learner as the current business-policy benchmark. Do not claim that the neural model is superior based only on expected incremental conversions. The neural model generates more expected conversions but also spends substantially more on incentives.

Before making a final business decision, run sensitivity analysis with realistic conversion value, profit margin, and treatment costs. The ranking could change if these assumptions change.

## Output files

The utility script produced:

- `results/evaluation/utility_summary.csv`
- `results/evaluation/utility_by_treatment.csv`
- `results/evaluation/t_learner_utility.csv`
- `results/evaluation/neural_utility.csv`
- `results/evaluation/neural_weighted_utility.csv`

