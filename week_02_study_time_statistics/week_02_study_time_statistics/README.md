# Week 02 — Mathematics & Statistics for Machine Learning: Study-time Statistics

## Purpose and limitations
This practical studies eight paired daily observations (study hours and quiz marks). It calculates descriptive statistics, vector operations, covariance/correlation, a controlled outlier comparison, and gradient-descent loss curves. The data are fictional teaching examples, not evidence about real students. Correlation describes association and does not establish causation.

## Data provenance and input definitions
Both CSV files are manually created synthetic data; no personal, confidential, or external data are used. Each row is one fictional day. `study_hours` is the number of hours studied and `quiz_marks` is a paired fictional mark. `walkthrough_study_data.csv` uses the eight sample pairs in the assignment clarification. `independent_study_data.csv` changes the input values for the independent task.

## Short implementation plan
1. Read the eight paired numeric values from CSV and validate their shape.
2. Calculate mean, median, population/sample variance and standard deviation.
3. Calculate dot product, population covariance and Pearson correlation.
4. Replace the largest study-hour value with 25 for a controlled outlier comparison.
5. Standardize both lists and run gradient descent from identical zero starting parameters at rates 0.01, 0.1 and 0.5.
6. Save statistics, outlier comparison, per-iteration losses, first-step cross-check, and a labelled loss plot.

## Dependencies
Python 3.9 or newer; NumPy, Pandas and Matplotlib. The project does not require scikit-learn or a model download.
```bash
python -m pip install -r requirements.txt
```

## Execution instructions
Run commands from this folder:
```bash
python src/study_statistics.py --input data/walkthrough_study_data.csv --prefix walkthrough
python src/study_statistics.py --input data/independent_study_data.csv --prefix independent
```
The first command reproduces the sample paired values given in the assignment clarification. The second runs the changed independent dataset. Each successful run prints actual statistics and loss values. Generated evidence is saved in `outputs/`.

## Calculation conventions
For study hours x, mean is sum(x)/N and median is the middle value (or average of the two middle values). Population variance and standard deviation use `ddof=0` (divide by N); sample variance and standard deviation use `ddof=1` (divide by N−1). The dot product is sum(x[i] * y[i]) for paired study-hours and marks. Covariance is population covariance (`ddof=0`); correlation is Pearson's coefficient.

For gradient descent, x and y are standardized using their population standard deviations. A linear model starts with intercept=0 and slope=0. The loss is half the mean squared error in standardized units. Each learning rate uses the same data, initialization and 250 updates. The three rates are 0.01, 0.1 and 0.5.

## Actual observations
See `outputs/independent_actual_output.txt` for the actual run. The independent data include a 6-hour maximum. In the controlled test, that value is replaced with 25 hours. The mean and population variance rise, while the median is less affected. See `outputs/independent_outlier_comparison.csv`. The loss CSV stores every iteration; compare final losses and inspect the PNG rather than assuming a larger rate is always better.

## Hand checks
The independent study-hour mean is 23.5 / 8 = 2.9375. Its population variance is 2.21484375 (sum of squared deviations divided by 8). The first gradient update is independently checked in `outputs/independent_first_step_check.csv`: after standardization and zero initialization, the first slope update is learning_rate × mean(x_standardized × y_standardized); the recorded iteration-1 loss is compared with the direct hand calculation.

## Boundary and failure behavior
- A constant vector has zero standard deviation, so Pearson correlation is undefined; the helper returns `None` instead of dividing by zero.
- Unequal paired-list lengths raise a `ValueError`.
- Empty input, missing/non-numeric values, or a row count other than eight are rejected with a useful message.
- Executed cases and actual outcomes are recorded in `tests/test_report.csv`; PASS is assigned only after the checks run.

## Limitation
The sample contains only eight synthetic observations. A single extreme value can strongly change the mean and variance, and the relationship between study hours and marks in invented data cannot be generalized to real learners or interpreted causally.
