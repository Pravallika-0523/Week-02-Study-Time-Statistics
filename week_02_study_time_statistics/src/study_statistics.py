
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
LEARNING_RATES = [0.01, 0.1, 0.5]
STEPS = 250

def safe_correlation(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    if len(x) != len(y):
        raise ValueError("Paired lists must have equal length.")
    if len(x) < 2:
        raise ValueError("At least two paired observations are required.")
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])

def summary_statistics(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    if len(x) != 8 or len(y) != 8:
        raise ValueError(f"Expected exactly 8 paired observations; received {len(x)} and {len(y)}.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Values must be numeric and non-missing.")
    return {
        "count": len(x),
        "mean_study_hours": float(np.mean(x)),
        "median_study_hours": float(np.median(x)),
        "population_variance_ddof0": float(np.var(x, ddof=0)),
        "sample_variance_ddof1": float(np.var(x, ddof=1)),
        "population_std_ddof0": float(np.std(x, ddof=0)),
        "sample_std_ddof1": float(np.std(x, ddof=1)),
        "dot_product_hours_marks": float(np.dot(x, y)),
        "population_covariance": float(np.cov(x, y, ddof=0)[0, 1]),
        "pearson_correlation": safe_correlation(x, y)
    }

def gradient_descent(x, y, learning_rate, steps=STEPS):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    if np.std(x) == 0 or np.std(y) == 0:
        raise ValueError("Gradient descent requires non-constant x and y.")
    # Standardize both variables so the learning-rate comparison is stable.
    xs = (x - x.mean()) / x.std()
    ys = (y - y.mean()) / y.std()
    intercept = 0.0; slope = 0.0
    losses = []
    for _ in range(steps):
        error = intercept + slope * xs - ys
        losses.append(float(np.mean(error ** 2) / 2))
        intercept_gradient = np.mean(error)
        slope_gradient = np.mean(error * xs)
        intercept -= learning_rate * intercept_gradient
        slope -= learning_rate * slope_gradient
    final_error = intercept + slope * xs - ys
    losses.append(float(np.mean(final_error ** 2) / 2))
    return losses

def load_data(path):
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Input table is empty.")
    required = {"study_hours", "quiz_marks"}
    if not required.issubset(df.columns):
        raise ValueError("Required columns: study_hours, quiz_marks.")
    x = pd.to_numeric(df["study_hours"], errors="coerce").to_numpy(float)
    y = pd.to_numeric(df["quiz_marks"], errors="coerce").to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Paired values must be numeric and non-missing.")
    return x, y

def run(input_path, prefix):
    x, y = load_data(input_path)
    stats = summary_statistics(x, y)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame([stats]).to_csv(OUT / f"{prefix}_statistics.csv", index=False)

    # Controlled outlier experiment: replace the largest study-hour value with 25.
    x_outlier = x.copy()
    x_outlier[np.argmax(x_outlier)] = 25.0
    outlier = {
        "condition": "largest study_hours replaced with 25.0",
        "original_mean": float(np.mean(x)),
        "outlier_mean": float(np.mean(x_outlier)),
        "original_median": float(np.median(x)),
        "outlier_median": float(np.median(x_outlier)),
        "original_population_variance": float(np.var(x, ddof=0)),
        "outlier_population_variance": float(np.var(x_outlier, ddof=0))
    }
    pd.DataFrame([outlier]).to_csv(OUT / f"{prefix}_outlier_comparison.csv", index=False)

    losses_by_rate = {rate: gradient_descent(x, y, rate) for rate in LEARNING_RATES}
    loss_rows = [
        {"learning_rate": rate, "iteration": i, "loss": loss}
        for rate, curve in losses_by_rate.items()
        for i, loss in enumerate(curve)
    ]
    pd.DataFrame(loss_rows).to_csv(OUT / f"{prefix}_gradient_descent_losses.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    for rate, curve in losses_by_rate.items():
        ax.plot(range(len(curve)), curve, label=f"Learning rate = {rate}")
    ax.set_title(f"Gradient Descent Loss vs Iteration ({prefix})")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Half mean squared error (standardized units)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / f"{prefix}_loss_plot.png", dpi=160)
    plt.close(fig)

    # First gradient step from intercept=slope=0, checked against direct formula.
    xs = (x - x.mean()) / x.std()
    ys = (y - y.mean()) / y.std()
    corr = float(np.mean(xs * ys))
    first_step = []
    for rate in LEARNING_RATES:
        calculated_slope = rate * corr
        first_loss = float(np.mean((calculated_slope * xs - ys) ** 2) / 2)
        first_step.append({"learning_rate": rate,
                           "hand_calculated_first_slope": calculated_slope,
                           "recorded_loss_iteration_1": losses_by_rate[rate][1],
                           "hand_calculated_loss_iteration_1": first_loss,
                           "absolute_difference": abs(losses_by_rate[rate][1] - first_loss)})
    pd.DataFrame(first_step).to_csv(OUT / f"{prefix}_first_step_check.csv", index=False)
    return stats, losses_by_rate, outlier

def main():
    parser = argparse.ArgumentParser(description="Study-time descriptive statistics and gradient descent.")
    parser.add_argument("--input", default=str(ROOT / "data" / "independent_study_data.csv"))
    parser.add_argument("--prefix", default="independent")
    args = parser.parse_args()
    stats, curves, outlier = run(Path(args.input), args.prefix)
    print(f"Input file: {Path(args.input).name}")
    print("Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print("Gradient descent (250 updates):")
    for rate, curve in curves.items():
        print(f"  rate={rate}: initial_loss={curve[0]:.8f}, final_loss={curve[-1]:.8f}")
    print("Outlier comparison:")
    for key, value in outlier.items():
        print(f"  {key}: {value}")
    print(f"Outputs: {OUT}")

if __name__ == "__main__":
    main()
