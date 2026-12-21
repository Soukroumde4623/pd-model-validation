# PD model and validation

A probability of default (PD) model built and validated on 30,000 credit card clients, of whom 22%
defaulted. The project follows the steps of a bank's internal model: scorecard, rating scale, margin
of conservatism, validation tests and Basel IRB risk weights.

![Grades](results/grades.png)

## Results on the validation sample

7,500 clients that were not used to build the model:

| Test | Result | Reading |
|---|---|---|
| Discrimination (AUC) | 0.757 (0.742 to 0.771) | Development: 0.764, so little overfitting |
| Boosting challenger (AUC) | 0.779 (0.765 to 0.792) | The scorecard gives up about 2 points for transparency |
| Kolmogorov-Smirnov | 0.407 | |
| Hosmer-Lemeshow p-value | 0.95 | No sign of miscalibration |
| Jeffreys test per grade | lowest p-value: 0.10 | No grade is significantly underestimated |
| Stability index | 0.002 | Expected, since the samples are drawn at random |

| Grade | Clients | Observed default rate | PD, best estimate | PD with margin |
|---|---|---|---|---|
| 1 | 473 | 5.5% | 5.6% | 7.1% |
| 2 | 2,048 | 10.0% | 9.8% | 10.7% |
| 3 | 1,940 | 13.7% | 13.6% | 14.7% |
| 4 | 578 | 17.6% | 17.7% | 19.9% |
| 5 | 1,033 | 24.8% | 25.6% | 27.3% |
| 6 | 736 | 42.3% | 41.5% | 43.9% |
| 7 | 692 | 71.4% | 69.2% | 71.3% |

**Point of attention.** Two segments are close to being underestimated: clients aged 30 to 49
(21.5% observed, 20.6% predicted) and clients with a credit limit above the median (16.4% observed,
15.6% predicted), with p-values of 8%. A validator would follow them over time.

## Method

1. **Data split.** 50% to develop the scorecard, 25% to set the grades and their PDs, 25% to validate.
2. **Features.** Eight behavioural variables: delays, utilisation, payments, credit limit. Sex, age,
   education and marital status are excluded, and only used to check how the model treats each group.
3. **Scorecard.** Monotonic weight-of-evidence bins, then logistic regression. Features with a negative
   or insignificant coefficient are removed. Four remain: credit limit, latest delay, number of
   late months and last payment relative to the limit.
4. **Rating scale.** Neighbouring score bands are merged until their default rates differ
   significantly, which gives 7 grades.
5. **Margin of conservatism.** The final PD is the 90% upper bound of the estimated default rate.
6. **Capital.** Basel risk weights for qualifying revolving retail exposures.

## Limits

- **No out-of-time test.** The data cover a single month of defaults (October 2005), around the
  time of a credit card crisis in Taiwan. A regulatory PD needs several years, a 12-month horizon and a long-run
  average.
- **Capital figures are illustrative.** Loss given default (75%) and the conversion factor (50%) are
  assumptions, since the data contain no information on losses. With such high PDs, the average risk
  weight reaches 162% and the expected loss rate 14%.
- **The margin covers estimation error only**, not data quality or changes in lending policy.

## Checks

The tests verify the implementation against outside references: risk weights reproduce the examples
published by the Basel Committee, AUC matches scikit-learn, and the statistical tests have the right size on simulated data.

```bash
pip install -e ".[dev]"
pytest
pdmodel --out results
```

## Data

Yeh, I. (2009), *Default of Credit Card Clients*, UCI Machine Learning Repository
([dataset 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)). Downloaded on
first run from a public mirror and not stored here.

## References

- Siddiqi (2017), *Intelligent Credit Scoring*
- DeLong, DeLong, Clarke-Pearson (1988), *Comparing the Areas under Two or More Correlated ROC Curves*
- European Central Bank (2019), *Instructions for Reporting the Validation Results of Internal Models*
- European Banking Authority (2017), *Guidelines on PD Estimation, LGD Estimation and the Treatment of Defaulted Exposures*
- Basel Committee on Banking Supervision, *CRE31: IRB Approach, Risk Weight Functions*
