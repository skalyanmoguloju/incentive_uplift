# Utility and ROI Analysis Report for multiple

## Purpose

This analysis converts each model's treatment recommendations into estimated business value. It compares expected incremental conversions with incentive costs and estimated profit.

These are model-based estimates, not observed realized revenue.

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

## Overall utility results

| Model | Expected incremental conversions | Incentive cost | Expected revenue | Expected net profit | ROI |
|---|---:|---:|---:|---:|---:|
| T-Learner | 467.50 | $9,768.00 | $9,350.04 | -$6,962.99 | -0.713 |
| Neural | 566.23 | $14,782.50 | $11,324.60 | -$11,385.12 | -0.770 |
| Neural weighted | 532.83 | $13,453.50 | $10,656.70 | -$10,256.49 | -0.762 |

## Interpretation

The T-Learner has the best business result under the baseline assumptions because it has the least-negative net profit and ROI. The neural models predict more incremental conversions, but they recommend costly BOGO treatment more often. Their additional expected revenue does not cover the additional incentive cost.

Therefore, the neural models should not be declared superior based only on expected incremental conversions or individual uplift metrics. The T-Learner is the current business-policy benchmark.

## Sensitivity analysis

The sensitivity analysis tested conversion values of `$10`, `$20`, `$30`, and `$50`, together with profit margins of `20%`, `30%`, `40%`, and `50%`.

The T-Learner remained the best policy by expected net profit and ROI in every tested scenario.

| Conversion value | Profit margin | T-Learner net profit | T-Learner ROI |
|---:|---:|---:|---:|
| $20 | 30% | -$6,962.99 | -0.713 |
| $30 | 40% | -$4,157.98 | -0.426 |
| $50 | 40% | -$417.96 | -0.043 |
| $50 | 50% | $1,919.55 | 0.197 |

Under the tested assumptions, the T-Learner becomes profitable only at the optimistic combination of `$50` value per incremental conversion and a `50%` profit margin.

## Recommendation

Use the T-Learner as the current business-policy benchmark. Before making a production decision, replace the assumed conversion value, profit margin, and reward-based treatment costs with validated business values.

## Generated files

- `results/evaluation/utility_summary.csv`
- `results/evaluation/utility_by_treatment.csv`
- `results/evaluation/utility_sensitivity.csv`
- `results/evaluation/t_learner_utility.csv`
- `results/evaluation/neural_utility.csv`
- `results/evaluation/neural_weighted_utility.csv`

