#最小二乘法和Soft-L1稳健拟合的对比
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


TRUE_CENTERS_GHZ = np.array([2.865, 2.878], dtype=float)
TRUE_DEPTHS = np.array([0.025, 0.020], dtype=float)
TRUE_FWHM_GHZ = np.array([0.008, 0.009], dtype=float)


def find_nearest_index(
    frequency_ghz: np.ndarray,
    target_frequency_ghz: float,
) -> int:
    """Return the index nearest to the requested frequency."""
    return int(
        np.argmin(
            np.abs(frequency_ghz - target_frequency_ghz)
        )
    )


def inject_outliers(
    frequency_ghz: np.ndarray,
    original_signal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inject deliberately strong asymmetric outliers.

    The asymmetric points around each resonance are designed to
    distort ordinary least-squares fitting. This is an illustrative
    stress test rather than a complete experimental noise model.
    """
    outlier_specifications = [
        # Baseline-region outliers
        (2.8300, +0.030),
        (2.8450, -0.030),

        # Asymmetric outliers around peak 1
        (2.8618, -0.025),
        (2.8624, -0.025),
        (2.8630, -0.025),
        (2.8636, -0.025),
        (2.8642, -0.025),

        (2.8658, +0.025),
        (2.8664, +0.025),
        (2.8670, +0.025),
        (2.8676, +0.025),
        (2.8682, +0.025),

        # Asymmetric outliers around peak 2
        (2.8748, +0.025),
        (2.8754, +0.025),
        (2.8760, +0.025),
        (2.8766, +0.025),
        (2.8772, +0.025),

        (2.8788, -0.025),
        (2.8794, -0.025),
        (2.8800, -0.025),
        (2.8806, -0.025),
        (2.8812, -0.025),

        # More baseline-region outliers
        (2.9000, +0.030),
        (2.9150, -0.030),
    ]

    contaminated_signal = original_signal.copy()
    outlier_indices: list[int] = []

    for target_frequency, offset in outlier_specifications:
        index = find_nearest_index(
            frequency_ghz,
            target_frequency,
        )

        contaminated_signal[index] += offset
        outlier_indices.append(index)

    return (
        contaminated_signal,
        np.array(outlier_indices, dtype=int),
    )


def fit_with_selected_loss(
    frequency_ghz: np.ndarray,
    fluorescence: np.ndarray,
    initial_parameters: np.ndarray,
    noise_std: float,
    loss_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the same data using a selected least-squares loss."""
    lower_bounds, upper_bounds = build_parameter_bounds(
        frequency_ghz,
        fluorescence,
    )

    fit_result = least_squares(
        fun=residual_function,
        x0=initial_parameters,
        args=(frequency_ghz, fluorescence),
        bounds=(lower_bounds, upper_bounds),
        loss=loss_name,
        f_scale=max(noise_std, 1e-4),
        max_nfev=10000,
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
    )

    if not fit_result.success:
        raise RuntimeError(
            f"{loss_name} fitting failed: "
            f"{fit_result.message}"
        )

    fitted_parameters = fit_result.x

    fitted_signal = double_lorentzian_model(
        frequency_ghz,
        fitted_parameters,
    )

    return fitted_parameters, fitted_signal


def calculate_metrics(
    method_name: str,
    fitted_parameters: np.ndarray,
    fitted_signal: np.ndarray,
    contaminated_signal: np.ndarray,
    clean_signal: np.ndarray,
    outlier_indices: np.ndarray,
) -> dict[str, float | str]:
    """Calculate fitting errors for one method."""
    fitted_peaks = extract_sorted_peaks(
        fitted_parameters
    )

    fitted_centers = np.array(
        [peak.center_ghz for peak in fitted_peaks],
        dtype=float,
    )

    fitted_depths = np.array(
        [peak.depth for peak in fitted_peaks],
        dtype=float,
    )

    fitted_fwhm = np.array(
        [peak.fwhm_ghz for peak in fitted_peaks],
        dtype=float,
    )

    inlier_mask = np.ones(
        contaminated_signal.size,
        dtype=bool,
    )
    inlier_mask[outlier_indices] = False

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

    model_rmse_against_clean = float(
        np.sqrt(
            np.mean(
                (
                    fitted_signal
                    - clean_signal
                ) ** 2
            )
        )
    )

    center_errors_mhz = (
        fitted_centers - TRUE_CENTERS_GHZ
    ) * 1000.0

    fwhm_errors_mhz = (
        fitted_fwhm - TRUE_FWHM_GHZ
    ) * 1000.0

    depth_errors = (
        fitted_depths - TRUE_DEPTHS
    )

    return {
        "method": method_name,
        "all_point_rmse": all_point_rmse,
        "inlier_rmse": inlier_rmse,
        "model_rmse_vs_clean": model_rmse_against_clean,
        "center_1_error_mhz": center_errors_mhz[0],
        "center_2_error_mhz": center_errors_mhz[1],
        "center_mae_mhz": float(
            np.mean(np.abs(center_errors_mhz))
        ),
        "fwhm_1_error_mhz": fwhm_errors_mhz[0],
        "fwhm_2_error_mhz": fwhm_errors_mhz[1],
        "fwhm_mae_mhz": float(
            np.mean(np.abs(fwhm_errors_mhz))
        ),
        "depth_mae": float(
            np.mean(np.abs(depth_errors))
        ),
    }


def print_fitted_parameters(
    method_name: str,
    fitted_parameters: np.ndarray,
) -> None:
    """Print detailed fitted peak parameters."""
    fitted_peaks = extract_sorted_peaks(
        fitted_parameters
    )

    print("\n" + "-" * 65)
    print(method_name)
    print("-" * 65)

    print(
        f"Baseline level: "
        f"{fitted_parameters[0]:.8f}"
    )
    print(
        f"Baseline slope: "
        f"{fitted_parameters[1]:.8f}"
    )

    for index, peak in enumerate(
        fitted_peaks,
        start=1,
    ):
        center_error_mhz = (
            peak.center_ghz
            - TRUE_CENTERS_GHZ[index - 1]
        ) * 1000.0

        print(
            f"Peak {index}: "
            f"center = {peak.center_ghz:.8f} GHz, "
            f"error = {center_error_mhz:+.4f} MHz, "
            f"depth = {peak.depth:.6f}, "
            f"FWHM = {peak.fwhm_ghz * 1000:.4f} MHz"
        )


def create_comparison_figures(
    frequency_ghz: np.ndarray,
    contaminated_signal: np.ndarray,
    clean_signal: np.ndarray,
    ordinary_fit: np.ndarray,
    robust_fit: np.ndarray,
    outlier_indices: np.ndarray,
    spectrum_figure_path: Path,
    error_figure_path: Path,
) -> None:
    """Create spectrum and model-error comparison figures."""
    plt.figure(figsize=(10, 5.5))

    plt.plot(
        frequency_ghz,
        contaminated_signal,
        linewidth=0.9,
        alpha=0.55,
        label="Spectrum with outliers",
    )

    plt.scatter(
        frequency_ghz[outlier_indices],
        contaminated_signal[outlier_indices],
        marker="x",
        s=55,
        zorder=6,
        label="Injected outliers",
    )

    plt.plot(
        frequency_ghz,
        clean_signal,
        linewidth=1.8,
        linestyle="--",
        label="True noise-free signal",
    )

    plt.plot(
        frequency_ghz,
        ordinary_fit,
        linewidth=2.0,
        label="Ordinary least squares",
    )

    plt.plot(
        frequency_ghz,
        robust_fit,
        linewidth=2.2,
        label="Soft-L1 robust fit",
    )

    plt.xlabel("Microwave frequency (GHz)")
    plt.ylabel("Normalized fluorescence")
    plt.title(
        "Ordinary and robust fitting under asymmetric outliers"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        spectrum_figure_path,
        dpi=300,
    )

    plt.figure(figsize=(10, 4.5))

    ordinary_model_error = (
        ordinary_fit - clean_signal
    ) * 1000.0

    robust_model_error = (
        robust_fit - clean_signal
    ) * 1000.0

    plt.plot(
        frequency_ghz,
        ordinary_model_error,
        linewidth=1.8,
        label="Ordinary least-squares error",
    )

    plt.plot(
        frequency_ghz,
        robust_model_error,
        linewidth=1.8,
        label="Soft-L1 robust-fit error",
    )

    plt.axhline(
        y=0.0,
        linestyle="--",
        linewidth=1.0,
    )

    plt.xlabel("Microwave frequency (GHz)")
    plt.ylabel(
        "Fit minus true signal "
        r"($\times 10^{-3}$)"
    )
    plt.title(
        "Error of fitted model relative to the true clean spectrum"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        error_figure_path,
        dpi=300,
    )

    plt.show()


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent

    input_path = (
        project_root
        / "data"
        / "synthetic"
        / "first_synthetic_odmr.csv"
    )

    contaminated_data_path = (
        project_root
        / "data"
        / "synthetic"
        / "outlier_contaminated_odmr.csv"
    )

    metrics_path = (
        project_root
        / "results"
        / "ordinary_vs_robust_metrics.csv"
    )

    spectrum_figure_path = (
        project_root
        / "results"
        / "ordinary_vs_robust_fit.png"
    )

    error_figure_path = (
        project_root
        / "results"
        / "ordinary_vs_robust_model_error.png"
    )

    data = pd.read_csv(input_path)

    frequency_ghz = data[
        "frequency_ghz"
    ].to_numpy(dtype=float)

    clean_signal = data[
        "clean_fluorescence"
    ].to_numpy(dtype=float)

    original_noisy_signal = data[
        "noisy_fluorescence"
    ].to_numpy(dtype=float)

    (
        contaminated_signal,
        outlier_indices,
    ) = inject_outliers(
        frequency_ghz,
        original_noisy_signal,
    )

    # Initial values are estimated from the original noisy spectrum.
    # This keeps the comparison focused on the effect of the loss
    # function rather than on failures of peak detection.
    (
        detected_indices,
        smoothed_signal,
        _,
        noise_std,
    ) = detect_odmr_dips(
        frequency_ghz,
        original_noisy_signal,
    )

    initial_parameters = build_initial_parameters(
        frequency_ghz,
        original_noisy_signal,
        detected_indices,
        smoothed_signal,
    )

    (
        ordinary_parameters,
        ordinary_fit,
    ) = fit_with_selected_loss(
        frequency_ghz,
        contaminated_signal,
        initial_parameters,
        noise_std,
        loss_name="linear",
    )

    (
        robust_parameters,
        robust_fit,
    ) = fit_with_selected_loss(
        frequency_ghz,
        contaminated_signal,
        initial_parameters,
        noise_std,
        loss_name="soft_l1",
    )

    ordinary_metrics = calculate_metrics(
        method_name="Ordinary least squares",
        fitted_parameters=ordinary_parameters,
        fitted_signal=ordinary_fit,
        contaminated_signal=contaminated_signal,
        clean_signal=clean_signal,
        outlier_indices=outlier_indices,
    )

    robust_metrics = calculate_metrics(
        method_name="Soft-L1 robust fitting",
        fitted_parameters=robust_parameters,
        fitted_signal=robust_fit,
        contaminated_signal=contaminated_signal,
        clean_signal=clean_signal,
        outlier_indices=outlier_indices,
    )

    metrics_table = pd.DataFrame(
        [
            ordinary_metrics,
            robust_metrics,
        ]
    )

    contaminated_table = pd.DataFrame(
        {
            "frequency_ghz": frequency_ghz,
            "clean_fluorescence": clean_signal,
            "original_noisy_fluorescence": original_noisy_signal,
            "contaminated_fluorescence": contaminated_signal,
            "is_outlier": False,
        }
    )

    contaminated_table.loc[
        outlier_indices,
        "is_outlier",
    ] = True

    contaminated_table.to_csv(
        contaminated_data_path,
        index=False,
    )

    metrics_table.to_csv(
        metrics_path,
        index=False,
    )

    print("=" * 80)
    print("ORDINARY LEAST SQUARES VS SOFT-L1 ROBUST FITTING")
    print("=" * 80)
    print(f"Number of data points: {frequency_ghz.size}")
    print(f"Number of injected outliers: {outlier_indices.size}")
    print(
        f"Outlier ratio: "
        f"{100.0 * outlier_indices.size / frequency_ghz.size:.2f}%"
    )

    print_fitted_parameters(
        "ORDINARY LEAST SQUARES",
        ordinary_parameters,
    )

    print_fitted_parameters(
        "SOFT-L1 ROBUST FITTING",
        robust_parameters,
    )

    print("\n" + "=" * 80)
    print("SUMMARY METRICS")
    print("=" * 80)

    print(
        metrics_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.8f}",
        )
    )

    create_comparison_figures(
        frequency_ghz,
        contaminated_signal,
        clean_signal,
        ordinary_fit,
        robust_fit,
        outlier_indices,
        spectrum_figure_path,
        error_figure_path,
    )

    print("\nSaved files:")
    print(contaminated_data_path)
    print(metrics_path)
    print(spectrum_figure_path)
    print(error_figure_path)


if __name__ == "__main__":
    main()