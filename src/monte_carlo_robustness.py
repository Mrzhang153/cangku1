"""Monte Carlo稳健性实验
实验内容：
异常点比例从0%增加到10%；
每种条件随机生成多条新光谱；
异常点位置、方向和大小随机变化；
普通最小二乘与Soft-L1使用完全相同的初值；
比较峰位误差、峰宽误差、模型RMSE和成功率"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from fitting import (
    build_initial_parameters,
    build_parameter_bounds,
    double_lorentzian_model,
    extract_sorted_peaks,
    residual_function,
)
from peak_detection import detect_odmr_dips
from simulation import ODMRPeak, generate_odmr_spectrum


# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------

TRUE_CENTERS_GHZ = np.array(
    [2.865, 2.878],
    dtype=float,
)

TRUE_DEPTHS = np.array(
    [0.025, 0.020],
    dtype=float,
)

TRUE_FWHM_GHZ = np.array(
    [0.008, 0.009],
    dtype=float,
)

OUTLIER_RATIOS = np.array(
    [0.00, 0.01, 0.03, 0.05, 0.08, 0.10],
    dtype=float,
)

# Use 30 first to verify that the program works.
# Later increase this to 100, 200, or 500 for formal experiments.
REPETITIONS = 30

NOISE_STD = 0.0015
OUTLIER_AMPLITUDE = 0.025
MASTER_RANDOM_SEED = 20260613


def inject_random_outliers(
    original_signal: np.ndarray,
    outlier_ratio: float,
    outlier_amplitude: float,
    random_generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Add random impulsive outliers to a spectrum.

    Outlier locations, signs, and magnitudes change in each trial.
    """
    if not 0.0 <= outlier_ratio <= 1.0:
        raise ValueError(
            "Outlier ratio must be between 0 and 1."
        )

    if outlier_amplitude < 0:
        raise ValueError(
            "Outlier amplitude cannot be negative."
        )

    contaminated_signal = original_signal.copy()
    number_of_points = contaminated_signal.size

    number_of_outliers = int(
        round(number_of_points * outlier_ratio)
    )

    if number_of_outliers == 0:
        return (
            contaminated_signal,
            np.array([], dtype=int),
        )

    outlier_indices = random_generator.choice(
        number_of_points,
        size=number_of_outliers,
        replace=False,
    )

    outlier_signs = random_generator.choice(
        np.array([-1.0, 1.0]),
        size=number_of_outliers,
        replace=True,
    )

    # Vary the magnitude between 70% and 130% of the nominal value.
    magnitude_factors = random_generator.uniform(
        low=0.7,
        high=1.3,
        size=number_of_outliers,
    )

    outlier_offsets = (
        outlier_signs
        * outlier_amplitude
        * magnitude_factors
    )

    contaminated_signal[outlier_indices] += outlier_offsets

    return contaminated_signal, outlier_indices


def fit_spectrum(
    frequency_ghz: np.ndarray,
    contaminated_signal: np.ndarray,
    initial_parameters: np.ndarray,
    noise_std: float,
    loss_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one spectrum using the selected loss function."""
    lower_bounds, upper_bounds = build_parameter_bounds(
        frequency_ghz,
        contaminated_signal,
    )

    fit_result = least_squares(
        fun=residual_function,
        x0=initial_parameters,
        args=(
            frequency_ghz,
            contaminated_signal,
        ),
        bounds=(
            lower_bounds,
            upper_bounds,
        ),
        loss=loss_name,
        f_scale=max(noise_std, 1e-4),
        max_nfev=10000,
        xtol=1e-11,
        ftol=1e-11,
        gtol=1e-11,
    )

    if not fit_result.success:
        raise RuntimeError(
            fit_result.message
        )

    fitted_parameters = fit_result.x

    fitted_signal = double_lorentzian_model(
        frequency_ghz,
        fitted_parameters,
    )

    return fitted_parameters, fitted_signal


def calculate_trial_metrics(
    fitted_parameters: np.ndarray,
    fitted_signal: np.ndarray,
    clean_signal: np.ndarray,
    contaminated_signal: np.ndarray,
    outlier_indices: np.ndarray,
) -> dict[str, float]:
    """Calculate parameter and model errors for one successful fit."""
    fitted_peaks = extract_sorted_peaks(
        fitted_parameters
    )

    fitted_centers = np.array(
        [
            peak.center_ghz
            for peak in fitted_peaks
        ],
        dtype=float,
    )

    fitted_depths = np.array(
        [
            peak.depth
            for peak in fitted_peaks
        ],
        dtype=float,
    )

    fitted_fwhm = np.array(
        [
            peak.fwhm_ghz
            for peak in fitted_peaks
        ],
        dtype=float,
    )

    center_errors_mhz = (
        fitted_centers
        - TRUE_CENTERS_GHZ
    ) * 1000.0

    fwhm_errors_mhz = (
        fitted_fwhm
        - TRUE_FWHM_GHZ
    ) * 1000.0

    depth_errors = (
        fitted_depths
        - TRUE_DEPTHS
    )

    model_rmse_vs_clean = float(
        np.sqrt(
            np.mean(
                (
                    fitted_signal
                    - clean_signal
                ) ** 2
            )
        )
    )

    all_point_rmse = float(
        np.sqrt(
            np.mean(
                (
                    fitted_signal
                    - contaminated_signal
                ) ** 2
            )
        )
    )

    inlier_mask = np.ones(
        contaminated_signal.size,
        dtype=bool,
    )

    inlier_mask[outlier_indices] = False

    inlier_rmse = float(
        np.sqrt(
            np.mean(
                (
                    fitted_signal[inlier_mask]
                    - contaminated_signal[inlier_mask]
                ) ** 2
            )
        )
    )

    return {
        "center_1_error_mhz": center_errors_mhz[0],
        "center_2_error_mhz": center_errors_mhz[1],
        "center_mae_mhz": float(
            np.mean(
                np.abs(center_errors_mhz)
            )
        ),
        "fwhm_1_error_mhz": fwhm_errors_mhz[0],
        "fwhm_2_error_mhz": fwhm_errors_mhz[1],
        "fwhm_mae_mhz": float(
            np.mean(
                np.abs(fwhm_errors_mhz)
            )
        ),
        "depth_mae": float(
            np.mean(
                np.abs(depth_errors)
            )
        ),
        "model_rmse_vs_clean": model_rmse_vs_clean,
        "all_point_rmse": all_point_rmse,
        "inlier_rmse": inlier_rmse,
    }


def generate_one_spectrum(
    random_generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate one new random noisy ODMR spectrum."""
    frequency_ghz = np.linspace(
        start=2.82,
        stop=2.92,
        num=501,
    )

    peaks = [
        ODMRPeak(
            center_ghz=TRUE_CENTERS_GHZ[0],
            depth=TRUE_DEPTHS[0],
            fwhm_ghz=TRUE_FWHM_GHZ[0],
        ),
        ODMRPeak(
            center_ghz=TRUE_CENTERS_GHZ[1],
            depth=TRUE_DEPTHS[1],
            fwhm_ghz=TRUE_FWHM_GHZ[1],
        ),
    ]

    simulation_seed = int(
        random_generator.integers(
            low=0,
            high=2**31 - 1,
        )
    )

    clean_signal, noisy_signal = generate_odmr_spectrum(
        frequency_ghz=frequency_ghz,
        peaks=peaks,
        baseline_level=1.0,
        baseline_slope=0.02,
        noise_std=NOISE_STD,
        random_seed=simulation_seed,
    )

    return (
        frequency_ghz,
        clean_signal,
        noisy_signal,
    )


def run_one_trial(
    outlier_ratio: float,
    repetition: int,
    random_generator: np.random.Generator,
) -> list[dict]:
    """Run ordinary and robust fitting on one random spectrum."""
    (
        frequency_ghz,
        clean_signal,
        noisy_signal,
    ) = generate_one_spectrum(
        random_generator
    )

    (
        contaminated_signal,
        outlier_indices,
    ) = inject_random_outliers(
        original_signal=noisy_signal,
        outlier_ratio=outlier_ratio,
        outlier_amplitude=OUTLIER_AMPLITUDE,
        random_generator=random_generator,
    )

    base_information = {
        "outlier_ratio": outlier_ratio,
        "outlier_percent": 100.0 * outlier_ratio,
        "repetition": repetition,
        "number_of_outliers": outlier_indices.size,
        "noise_std_true": NOISE_STD,
        "outlier_amplitude": OUTLIER_AMPLITUDE,
    }

    trial_rows: list[dict] = []

    try:
        # Initial values are obtained before injecting outliers.
        # This experiment therefore isolates the influence of the
        # fitting loss function.
        (
            detected_indices,
            smoothed_signal,
            _,
            estimated_noise_std,
        ) = detect_odmr_dips(
            frequency_ghz,
            noisy_signal,
        )

        initial_parameters = build_initial_parameters(
            frequency_ghz,
            noisy_signal,
            detected_indices,
            smoothed_signal,
        )

    except Exception as error:
        for method_name in [
            "Ordinary least squares",
            "Soft-L1 robust fitting",
        ]:
            trial_rows.append(
                {
                    **base_information,
                    "method": method_name,
                    "success": False,
                    "error_message": (
                        "Initialization failure: "
                        f"{error}"
                    ),
                }
            )

        return trial_rows

    method_settings = [
        (
            "Ordinary least squares",
            "linear",
        ),
        (
            "Soft-L1 robust fitting",
            "soft_l1",
        ),
    ]

    for method_name, loss_name in method_settings:
        try:
            (
                fitted_parameters,
                fitted_signal,
            ) = fit_spectrum(
                frequency_ghz=frequency_ghz,
                contaminated_signal=contaminated_signal,
                initial_parameters=initial_parameters,
                noise_std=estimated_noise_std,
                loss_name=loss_name,
            )

            metrics = calculate_trial_metrics(
                fitted_parameters=fitted_parameters,
                fitted_signal=fitted_signal,
                clean_signal=clean_signal,
                contaminated_signal=contaminated_signal,
                outlier_indices=outlier_indices,
            )

            trial_rows.append(
                {
                    **base_information,
                    "method": method_name,
                    "success": True,
                    "error_message": "",
                    **metrics,
                }
            )

        except Exception as error:
            trial_rows.append(
                {
                    **base_information,
                    "method": method_name,
                    "success": False,
                    "error_message": str(error),
                }
            )

    return trial_rows


def create_summary_table(
    raw_results: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate repeated trials for each method and contamination level."""
    grouping_columns = [
        "outlier_ratio",
        "outlier_percent",
        "method",
    ]

    attempted_trials = (
        raw_results
        .groupby(grouping_columns)
        .size()
        .reset_index(
            name="attempted_trials"
        )
    )

    success_counts = (
        raw_results
        .groupby(grouping_columns)["success"]
        .sum()
        .reset_index(
            name="successful_trials"
        )
    )

    successful_results = raw_results[
        raw_results["success"]
    ].copy()

    metric_summary = (
        successful_results
        .groupby(grouping_columns)
        .agg(
            center_mae_mean_mhz=(
                "center_mae_mhz",
                "mean",
            ),
            center_mae_std_mhz=(
                "center_mae_mhz",
                "std",
            ),
            center_mae_median_mhz=(
                "center_mae_mhz",
                "median",
            ),
            fwhm_mae_mean_mhz=(
                "fwhm_mae_mhz",
                "mean",
            ),
            fwhm_mae_std_mhz=(
                "fwhm_mae_mhz",
                "std",
            ),
            depth_mae_mean=(
                "depth_mae",
                "mean",
            ),
            model_rmse_mean=(
                "model_rmse_vs_clean",
                "mean",
            ),
            model_rmse_std=(
                "model_rmse_vs_clean",
                "std",
            ),
            inlier_rmse_mean=(
                "inlier_rmse",
                "mean",
            ),
            all_point_rmse_mean=(
                "all_point_rmse",
                "mean",
            ),
        )
        .reset_index()
    )

    summary = attempted_trials.merge(
        success_counts,
        on=grouping_columns,
        how="left",
    )

    summary = summary.merge(
        metric_summary,
        on=grouping_columns,
        how="left",
    )

    summary["success_rate"] = (
        summary["successful_trials"]
        / summary["attempted_trials"]
    )

    summary["center_mae_sem_mhz"] = (
        summary["center_mae_std_mhz"]
        / np.sqrt(
            summary["successful_trials"]
        )
    )

    summary["model_rmse_sem"] = (
        summary["model_rmse_std"]
        / np.sqrt(
            summary["successful_trials"]
        )
    )

    return summary


def plot_center_error(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot mean center-frequency error versus outlier ratio."""
    plt.figure(figsize=(8.5, 5.2))

    for method_name in summary["method"].unique():
        method_data = summary[
            summary["method"] == method_name
        ].sort_values(
            "outlier_percent"
        )

        plt.errorbar(
            method_data["outlier_percent"],
            method_data["center_mae_mean_mhz"],
            yerr=method_data[
                "center_mae_sem_mhz"
            ].fillna(0.0),
            marker="o",
            capsize=4,
            linewidth=1.8,
            label=method_name,
        )

    plt.xlabel("Outlier ratio (%)")
    plt.ylabel("Mean peak-center MAE (MHz)")
    plt.title(
        "Peak-center error under random outlier contamination"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
    )


def plot_model_rmse(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot model error relative to the true noise-free spectrum."""
    plt.figure(figsize=(8.5, 5.2))

    for method_name in summary["method"].unique():
        method_data = summary[
            summary["method"] == method_name
        ].sort_values(
            "outlier_percent"
        )

        plt.errorbar(
            method_data["outlier_percent"],
            method_data["model_rmse_mean"],
            yerr=method_data[
                "model_rmse_sem"
            ].fillna(0.0),
            marker="o",
            capsize=4,
            linewidth=1.8,
            label=method_name,
        )

    plt.xlabel("Outlier ratio (%)")
    plt.ylabel("RMSE relative to true clean spectrum")
    plt.title(
        "Fitted-model error under random outlier contamination"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
    )


def plot_success_rate(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot fitting success rate."""
    plt.figure(figsize=(8.5, 5.2))

    for method_name in summary["method"].unique():
        method_data = summary[
            summary["method"] == method_name
        ].sort_values(
            "outlier_percent"
        )

        plt.plot(
            method_data["outlier_percent"],
            100.0 * method_data["success_rate"],
            marker="o",
            linewidth=1.8,
            label=method_name,
        )

    plt.xlabel("Outlier ratio (%)")
    plt.ylabel("Successful fitting trials (%)")
    plt.ylim(0.0, 105.0)
    plt.title(
        "Fitting success rate under random contamination"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
    )


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    results_directory = project_root / "results"

    results_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_results_path = (
        results_directory
        / "monte_carlo_raw_results.csv"
    )

    summary_path = (
        results_directory
        / "monte_carlo_summary.csv"
    )

    center_error_figure_path = (
        results_directory
        / "monte_carlo_center_error.png"
    )

    model_rmse_figure_path = (
        results_directory
        / "monte_carlo_model_rmse.png"
    )

    success_rate_figure_path = (
        results_directory
        / "monte_carlo_success_rate.png"
    )

    random_generator = np.random.default_rng(
        MASTER_RANDOM_SEED
    )

    all_rows: list[dict] = []

    total_trials = (
        len(OUTLIER_RATIOS)
        * REPETITIONS
    )

    completed_trials = 0

    print("=" * 72)
    print("MONTE CARLO ROBUST-FITTING EXPERIMENT")
    print("=" * 72)
    print(f"Repetitions per condition: {REPETITIONS}")
    print(f"Total generated spectra: {total_trials}")
    print(f"Noise standard deviation: {NOISE_STD}")
    print(f"Outlier amplitude: {OUTLIER_AMPLITUDE}")
    print("=" * 72)

    for outlier_ratio in OUTLIER_RATIOS:
        for repetition in range(REPETITIONS):
            trial_rows = run_one_trial(
                outlier_ratio=float(outlier_ratio),
                repetition=repetition,
                random_generator=random_generator,
            )

            all_rows.extend(
                trial_rows
            )

            completed_trials += 1

            if (
                completed_trials % 10 == 0
                or completed_trials == total_trials
            ):
                print(
                    f"Progress: "
                    f"{completed_trials}/{total_trials}"
                )

    raw_results = pd.DataFrame(
        all_rows
    )

    summary = create_summary_table(
        raw_results
    )

    raw_results.to_csv(
        raw_results_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    plot_center_error(
        summary,
        center_error_figure_path,
    )

    plot_model_rmse(
        summary,
        model_rmse_figure_path,
    )

    plot_success_rate(
        summary,
        success_rate_figure_path,
    )

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)

    display_columns = [
        "outlier_percent",
        "method",
        "successful_trials",
        "success_rate",
        "center_mae_mean_mhz",
        "fwhm_mae_mean_mhz",
        "model_rmse_mean",
        "inlier_rmse_mean",
        "all_point_rmse_mean",
    ]

    print(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.7f}",
        )
    )

    print("\nSaved files:")
    print(raw_results_path)
    print(summary_path)
    print(center_error_figure_path)
    print(model_rmse_figure_path)
    print(success_rate_figure_path)

    plt.show()


if __name__ == "__main__":
    main()