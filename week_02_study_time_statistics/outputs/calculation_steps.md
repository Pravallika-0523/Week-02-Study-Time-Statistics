# Calculation steps — independent dataset

Study hours: [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 6.0]
Quiz marks: [40, 46, 53, 59, 65, 72, 78, 91]

1. Mean = (1 + 1.5 + 2 + 2.5 + 3 + 3.5 + 4 + 6) / 8 = 23.5 / 8 = 2.9375.
2. Median = (2.5 + 3.0) / 2 = 2.75.
3. Population variance = sum((x - mean)^2) / 8 = 2.21484375.
4. Sample variance = sum((x - mean)^2) / 7 = 2.53125.
5. Standard deviations are square roots of the respective variances.
6. Dot product = sum(study_hours[i] × quiz_marks[i]); covariance and Pearson correlation use paired observations.
7. Gradient descent uses standardized values, zero initial intercept/slope, and rates 0.01, 0.1 and 0.5. The first-step formula and numerical comparison are saved in `independent_first_step_check.csv`.
