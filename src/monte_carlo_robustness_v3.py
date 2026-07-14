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


# ============================================================
# 1. True ODMR parameters
# ============================================================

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


# ============================================================
# 2. Monte Carlo experiment settings
# ============================================================

OUTLIER_RATIOS = np.array(
    [0.00, 0.01, 0.03, 0.05, 0.08, 0.10],
    dtype=float,
)

# Formal experiment:
# 6 contamination levels × 200 spectra = 1200 spectra.
# Each spectrum is fitted with two methods, giving 2400 fits.
REPETITIONS = 200

NOISE_STD = 0.0015
OUTLIER_AMPLITUDE = 0.025

MASTER_RANDOM_SEED = 20260613


# ============================================================
# 3. Physical-validity criteria
# ============================================================

# Both resonance-center errors must be <= 0.5 MHz.
CENTER_ERROR_LIMIT_MHZ = 0.5

# Both FWHM errors must be <= 2.0 MHz.
FWHM_ERROR_LIMIT_MHZ = 2.0

# Relative errors of both peak depths must be <= 30%.
RELATIVE_DEPTH_ERROR_LIMIT = 0.30


def inject_random_outliers(
    original_signal: np.ndarray,
    outlier_ratio: float,
    outlier_amplitude: float,
    random_generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inject random impulsive outliers into one ODMR spectrum.

    Outlier locations, signs, and amplitudes are independently
    randomized in every Monte Carlo trial.

    Parameters
    ----------
    original_signal:
        Original noisy ODMR spectrum.
    outlier_ratio:
        Fraction of spectral points contaminated by outliers.
    outlier_amplitude:
        Nominal absolute outlier amplitude.
    random_generator:
        NumPy random-number generator.

    Returns
    -------
    contaminated_signal:
        Spectrum after outlier injection.
    outlier_indices:
        Indices of injected outlier points.
    """
    if original_signal.ndim != 1:
        raise ValueError(
            "The original signal must be one-dimensional."
        )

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

    # Each outlier amplitude is between 70% and 130%
    # of the nominal amplitude.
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
    estimated_noise_std: float,
    loss_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit one ODMR spectrum using the selected loss function.

    loss_name='linear':
        Ordinary least-squares fitting.

    loss_name='soft_l1':
        Robust Soft-L1 fitting.
    """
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
        f_scale=max(
            estimated_noise_std,
            1e-4,
        ),
        max_nfev=10000,
        xtol=1e-11,
        ftol=1e-11,
        gtol=1e-11,
    )

    if not fit_result.success:
        raise RuntimeError(
            f"Fitting failed: {fit_result.message}"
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
) -> dict[str, float | bool]:
    """
    Calculate parameter errors, signal errors, and physical validity
    for one successful fit.
    """
    fitted_peaks = extract_sorted_peaks(
        fitted_parameters
    )

    if len(fitted_peaks) != 2:
        raise ValueError(
            "Exactly two fitted peaks are required."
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

    relative_depth_errors = (
        np.abs(depth_errors)
        / TRUE_DEPTHS
    )

    physical_valid = bool(
        np.all(
            np.abs(center_errors_mhz)
            <= CENTER_ERROR_LIMIT_MHZ
        )
        and np.all(
            np.abs(fwhm_errors_mhz)
            <= FWHM_ERROR_LIMIT_MHZ
        )
        and np.all(
            relative_depth_errors
            <= RELATIVE_DEPTH_ERROR_LIMIT
        )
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

    if outlier_indices.size > 0:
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
        "center_1_error_mhz": float(
            center_errors_mhz[0]
        ),
        "center_2_error_mhz": float(
            center_errors_mhz[1]
        ),
        "center_mae_mhz": float(
            np.mean(
                np.abs(center_errors_mhz)
            )
        ),
        "max_center_abs_error_mhz": float(
            np.max(
                np.abs(center_errors_mhz)
            )
        ),
        "fwhm_1_error_mhz": float(
            fwhm_errors_mhz[0]
        ),
        "fwhm_2_error_mhz": float(
            fwhm_errors_mhz[1]
        ),
        "fwhm_mae_mhz": float(
            np.mean(
                np.abs(fwhm_errors_mhz)
            )
        ),
        "max_fwhm_abs_error_mhz": float(
            np.max(
                np.abs(fwhm_errors_mhz)
            )
        ),
        "depth_1_error": float(
            depth_errors[0]
        ),
        "depth_2_error": float(
            depth_errors[1]
        ),
        "depth_mae": float(
            np.mean(
                np.abs(depth_errors)
            )
        ),
        "max_relative_depth_error": float(
            np.max(relative_depth_errors)
        ),
        "model_rmse_vs_clean": model_rmse_vs_clean,
        "all_point_rmse": all_point_rmse,
        "inlier_rmse": inlier_rmse,
        "physical_valid": physical_valid,
    }


def generate_one_spectrum(
    random_generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a new independent noisy two-peak ODMR spectrum.
    """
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


def create_failure_rows(
    base_information: dict,
    error_message: str,
) -> list[dict]:
    """
    Create failure records for both fitting methods.
    """
    method_names = [
        "Ordinary least squares",
        "Soft-L1 robust fitting",
    ]

    rows: list[dict] = []

    for method_name in method_names:
        rows.append(
            {
                **base_information,
                "method": method_name,
                "success": False,
                "physical_valid": False,
                "error_message": error_message,
            }
        )

    return rows


def run_one_trial(
    outlier_ratio: float,
    repetition: int,
    random_generator: np.random.Generator,
) -> list[dict]:
    """
    Run ordinary and robust fitting for one random spectrum.

    Important
    ---------
    Initial parameters are calculated from the original noisy spectrum
    before outlier injection. Therefore, this experiment isolates the
    influence of the fitting loss function.
    """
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
        "outlier_ratio": float(outlier_ratio),
        "outlier_percent": float(
            100.0 * outlier_ratio
        ),
        "repetition": int(repetition),
        "number_of_outliers": int(
            outlier_indices.size
        ),
        "noise_std_true": float(NOISE_STD),
        "outlier_amplitude": float(
            OUTLIER_AMPLITUDE
        ),
    }

    try:
        (
            detected_indices,
            smoothed_signal,
            _,
            estimated_noise_std,
        ) = detect_odmr_dips(
            frequency_ghz,
            contaminated_signal,
        )

        initial_parameters = build_initial_parameters(
            frequency_ghz,
            contaminated_signal,
            detected_indices,
            smoothed_signal,
        )

    except Exception as error:
        return create_failure_rows(
            base_information=base_information,
            error_message=(
                "Initialization failure: "
                f"{error}"
            ),
        )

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

    trial_rows: list[dict] = []

    for method_name, loss_name in method_settings:
        try:
            (
                fitted_parameters,
                fitted_signal,
            ) = fit_spectrum(
                frequency_ghz=frequency_ghz,
                contaminated_signal=contaminated_signal,
                initial_parameters=initial_parameters,
                estimated_noise_std=estimated_noise_std,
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
                    "physical_valid": False,
                    "error_message": str(error),
                }
            )

    return trial_rows


def create_summary_table(
    raw_results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate repeated Monte Carlo trials for each method and
    contamination condition.
    """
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

    physically_valid_counts = (
        raw_results
        .groupby(grouping_columns)["physical_valid"]
        .sum()
        .reset_index(
            name="physically_valid_trials"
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
            depth_mae_std=(
                "depth_mae",
                "std",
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
            maximum_center_error_mean_mhz=(
                "max_center_abs_error_mhz",
                "mean",
            ),
            maximum_fwhm_error_mean_mhz=(
                "max_fwhm_abs_error_mhz",
                "mean",
            ),
            maximum_relative_depth_error_mean=(
                "max_relative_depth_error",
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
        physically_valid_counts,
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

    summary["physical_valid_rate"] = (
        summary["physically_valid_trials"]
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

    # Approximate 95% confidence intervals of the mean.
    summary["center_mae_ci95_mhz"] = (
        1.96
        * summary["center_mae_sem_mhz"]
    )

    summary["model_rmse_ci95"] = (
        1.96
        * summary["model_rmse_sem"]
    )

    return summary


def plot_center_error(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Plot peak-center MAE with approximate 95% confidence intervals.
    """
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
                "center_mae_ci95_mhz"
            ].fillna(0.0),
            marker="o",
            capsize=4,
            linewidth=1.8,
            label=method_name,
        )

    plt.xlabel("Outlier ratio (%)")
    plt.ylabel("Mean peak-center MAE (MHz)")
    plt.title(
        "Peak-center error under random outlier contamination\n"
        "Error bars show approximate 95% confidence intervals"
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
    """
    Plot fitted-model error relative to the true clean spectrum.
    """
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
                "model_rmse_ci95"
            ].fillna(0.0),
            marker="o",
            capsize=4,
            linewidth=1.8,
            label=method_name,
        )

    plt.xlabel("Outlier ratio (%)")
    plt.ylabel(
        "RMSE relative to true clean spectrum"
    )
    plt.title(
        "Fitted-model error under random outlier contamination\n"
        "Error bars show approximate 95% confidence intervals"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
    )


def plot_optimizer_success_rate(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Plot numerical optimizer success rate.

    This only shows whether the optimizer reported convergence.
    It does not guarantee that the fitted physical parameters
    are accurate.
    """
    plt.figure(figsize=(8.5, 5.2))

    for method_name in summary["method"].unique():
        method_data = summary[
            summary["method"] == method_name
        ].sort_values(
            "outlier_percent"
        )

        plt.plot(
            method_data["outlier_percent"],
            100.0
            * method_data["success_rate"],
            marker="o",
            linewidth=1.8,
            label=method_name,
        )

    plt.xlabel("Outlier ratio (%)")
    plt.ylabel("Optimizer convergence rate (%)")
    plt.ylim(0.0, 105.0)
    plt.title(
        "Numerical optimizer convergence rate"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
    )


def plot_physical_valid_rate(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Plot the fraction of trials satisfying all predefined
    physical-accuracy criteria.
    """
    plt.figure(figsize=(8.5, 5.2))

    for method_name in summary["method"].unique():
        method_data = summary[
            summary["method"] == method_name
        ].sort_values(
            "outlier_percent"
        )

        plt.plot(
            method_data["outlier_percent"],
            100.0
            * method_data["physical_valid_rate"],
            marker="o",
            linewidth=1.8,
            label=method_name,
        )

    plt.xlabel("Outlier ratio (%)")
    plt.ylabel(
        "Physically valid fitting trials (%)"
    )
    plt.ylim(0.0, 105.0)
    plt.title(
        "Physically valid fitting rate under random contamination"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
    )


def main() -> None:
    project_root = (
        Path(__file__).resolve().parent.parent
    )

    results_directory = (
        project_root / "results"
    )

    results_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_results_path = (
        results_directory
        / "monte_carlo_v2_raw_results.csv"
    )

    summary_path = (
        results_directory
        / "monte_carlo_v2_summary.csv"
    )

    center_error_figure_path = (
        results_directory
        / "monte_carlo_v2_center_error.png"
    )

    model_rmse_figure_path = (
        results_directory
        / "monte_carlo_v2_model_rmse.png"
    )

    optimizer_success_figure_path = (
        results_directory
        / "monte_carlo_v2_optimizer_success_rate.png"
    )

    physical_valid_figure_path = (
        results_directory
        / "monte_carlo_v2_physical_valid_rate.png"
    )

    random_generator = np.random.default_rng(
        MASTER_RANDOM_SEED
    )

    all_rows: list[dict] = []

    total_spectra = (
        len(OUTLIER_RATIOS)
        * REPETITIONS
    )

    total_fits = (
        total_spectra * 2
    )

    completed_spectra = 0

    print("=" * 78)
    print("MONTE CARLO ROBUST-FITTING EXPERIMENT V2")
    print("=" * 78)
    print(
        f"Repetitions per contamination condition: "
        f"{REPETITIONS}"
    )
    print(
        f"Total generated spectra: "
        f"{total_spectra}"
    )
    print(
        f"Total fitting operations: "
        f"{total_fits}"
    )
    print(
        f"Gaussian-noise standard deviation: "
        f"{NOISE_STD}"
    )
    print(
        f"Nominal outlier amplitude: "
        f"{OUTLIER_AMPLITUDE}"
    )

    print("-" * 78)
    print("Physical-validity requirements")
    print(
        f"Maximum absolute center error: "
        f"{CENTER_ERROR_LIMIT_MHZ:.3f} MHz"
    )
    print(
        f"Maximum absolute FWHM error: "
        f"{FWHM_ERROR_LIMIT_MHZ:.3f} MHz"
    )
    print(
        f"Maximum relative depth error: "
        f"{100.0 * RELATIVE_DEPTH_ERROR_LIMIT:.1f}%"
    )
    print("=" * 78)

    for outlier_ratio in OUTLIER_RATIOS:
        print(
            f"\nStarting outlier ratio: "
            f"{100.0 * outlier_ratio:.1f}%"
        )

        for repetition in range(REPETITIONS):
            trial_rows = run_one_trial(
                outlier_ratio=float(
                    outlier_ratio
                ),
                repetition=repetition,
                random_generator=random_generator,
            )

            all_rows.extend(
                trial_rows
            )

            completed_spectra += 1

            if (
                completed_spectra % 50 == 0
                or completed_spectra
                == total_spectra
            ):
                print(
                    f"Progress: "
                    f"{completed_spectra}/"
                    f"{total_spectra} spectra"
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

    plot_optimizer_success_rate(
        summary,
        optimizer_success_figure_path,
    )

    plot_physical_valid_rate(
        summary,
        physical_valid_figure_path,
    )

    print("\n" + "=" * 100)
    print("MONTE CARLO SUMMARY")
    print("=" * 100)

    display_columns = [
        "outlier_percent",
        "method",
        "attempted_trials",
        "successful_trials",
        "success_rate",
        "physically_valid_trials",
        "physical_valid_rate",
        "center_mae_mean_mhz",
        "fwhm_mae_mean_mhz",
        "depth_mae_mean",
        "model_rmse_mean",
        "inlier_rmse_mean",
        "all_point_rmse_mean",
    ]

    print(
        summary[
            display_columns
        ].to_string(
            index=False,
            float_format=(
                lambda value: f"{value:.7f}"
            ),
        )
    )

    failed_results = raw_results[
        ~raw_results["success"]
    ]

    print("\n" + "=" * 100)
    print("FAILURE INFORMATION")
    print("=" * 100)
    print(
        f"Number of failed fitting records: "
        f"{len(failed_results)}"
    )

    if not failed_results.empty:
        failure_summary = (
            failed_results
            .groupby(
                [
                    "outlier_percent",
                    "method",
                    "error_message",
                ]
            )
            .size()
            .reset_index(
                name="count"
            )
        )

        print(
            failure_summary.to_string(
                index=False
            )
        )

    print("\n" + "=" * 100)
    print("SAVED FILES")
    print("=" * 100)
    print(raw_results_path)
    print(summary_path)
    print(center_error_figure_path)
    print(model_rmse_figure_path)
    print(optimizer_success_figure_path)
    print(physical_valid_figure_path)

    plt.show()


if __name__ == "__main__":
    main()