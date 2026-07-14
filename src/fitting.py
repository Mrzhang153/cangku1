from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from peak_detection import detect_odmr_dips


@dataclass(frozen=True)
class FittedPeak:
    """Fitted parameters of one ODMR resonance dip."""

    center_ghz: float
    depth: float
    fwhm_ghz: float


def lorentzian_dip(
    frequency_ghz: np.ndarray,
    center_ghz: float,
    depth: float,
    fwhm_ghz: float,
) -> np.ndarray:
    """Calculate one Lorentzian fluorescence dip."""
    normalized_offset = (
        2.0 * (frequency_ghz - center_ghz) / fwhm_ghz
    )

    return depth / (1.0 + normalized_offset**2)


def double_lorentzian_model(
    frequency_ghz: np.ndarray,
    parameters: np.ndarray,
) -> np.ndarray:
    """
    Two-Lorentzian ODMR model with a linear baseline.

    Parameter order
    ---------------
    parameters[0]: baseline level
    parameters[1]: baseline slope
    parameters[2]: peak 1 center
    parameters[3]: peak 1 depth
    parameters[4]: peak 1 FWHM
    parameters[5]: peak 2 center
    parameters[6]: peak 2 depth
    parameters[7]: peak 2 FWHM
    """
    (
        baseline_level,
        baseline_slope,
        center_1,
        depth_1,
        fwhm_1,
        center_2,
        depth_2,
        fwhm_2,
    ) = parameters

    frequency_center = float(np.mean(frequency_ghz))

    signal = (
        baseline_level
        + baseline_slope * (frequency_ghz - frequency_center)
    )

    signal -= lorentzian_dip(
        frequency_ghz,
        center_1,
        depth_1,
        fwhm_1,
    )

    signal -= lorentzian_dip(
        frequency_ghz,
        center_2,
        depth_2,
        fwhm_2,
    )

    return signal


def residual_function(
    parameters: np.ndarray,
    frequency_ghz: np.ndarray,
    measured_signal: np.ndarray,
) -> np.ndarray:
    """Residual used by scipy least_squares."""
    predicted_signal = double_lorentzian_model(
        frequency_ghz,
        parameters,
    )

    return predicted_signal - measured_signal


def estimate_linear_baseline(
    frequency_ghz: np.ndarray,
    fluorescence: np.ndarray,
) -> tuple[float, float]:
    """
    Estimate the linear baseline using points near both spectrum edges.

    Resonance dips are usually located away from the outer edges, so
    the edge points provide a useful first baseline estimate.
    """
    number_of_points = frequency_ghz.size
    edge_count = max(20, int(0.15 * number_of_points))

    edge_indices = np.concatenate(
        (
            np.arange(edge_count),
            np.arange(number_of_points - edge_count, number_of_points),
        )
    )

    frequency_center = float(np.mean(frequency_ghz))
    centered_frequency = frequency_ghz - frequency_center

    slope, level = np.polyfit(
        centered_frequency[edge_indices],
        fluorescence[edge_indices],
        deg=1,
    )

    return float(level), float(slope)


def build_initial_parameters(
    frequency_ghz: np.ndarray,
    fluorescence: np.ndarray,
    detected_indices: np.ndarray,
    smoothed_signal: np.ndarray,
) -> np.ndarray:
    """Construct fitting initial values from automatic peak detection."""
    if detected_indices.size != 2:
        raise ValueError(
            "This first fitting program requires exactly two detected peaks. "
            f"Current detected peak count: {detected_indices.size}"
        )

    baseline_level, baseline_slope = estimate_linear_baseline(
        frequency_ghz,
        fluorescence,
    )

    frequency_center = float(np.mean(frequency_ghz))

    peak_initial_values: list[float] = []

    for index in detected_indices:
        peak_center = float(frequency_ghz[index])

        local_baseline = (
            baseline_level
            + baseline_slope * (peak_center - frequency_center)
        )

        estimated_depth = max(
            local_baseline - float(smoothed_signal[index]),
            0.002,
        )

        initial_fwhm = 0.008

        peak_initial_values.extend(
            [
                peak_center,
                estimated_depth,
                initial_fwhm,
            ]
        )

    return np.array(
        [
            baseline_level,
            baseline_slope,
            *peak_initial_values,
        ],
        dtype=float,
    )


def build_parameter_bounds(
    frequency_ghz: np.ndarray,
    fluorescence: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Create physically reasonable lower and upper parameter bounds."""
    minimum_frequency = float(np.min(frequency_ghz))
    maximum_frequency = float(np.max(frequency_ghz))

    minimum_signal = float(np.min(fluorescence))
    maximum_signal = float(np.max(fluorescence))

    lower_bounds = np.array(
        [
            minimum_signal - 0.05,  # baseline level
            -1.0,                   # baseline slope
            minimum_frequency,      # peak 1 center
            0.0001,                 # peak 1 depth
            0.0005,                 # peak 1 FWHM
            minimum_frequency,      # peak 2 center
            0.0001,                 # peak 2 depth
            0.0005,                 # peak 2 FWHM
        ],
        dtype=float,
    )

    upper_bounds = np.array(
        [
            maximum_signal + 0.05,  # baseline level
            1.0,                    # baseline slope
            maximum_frequency,      # peak 1 center
            0.20,                   # peak 1 depth
            0.050,                  # peak 1 FWHM
            maximum_frequency,      # peak 2 center
            0.20,                   # peak 2 depth
            0.050,                  # peak 2 FWHM
        ],
        dtype=float,
    )

    return lower_bounds, upper_bounds


def fit_double_lorentzian(
    frequency_ghz: np.ndarray,
    fluorescence: np.ndarray,
    initial_parameters: np.ndarray,
    noise_std: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Fit the spectrum using bounded robust nonlinear least squares.

    soft_l1 behaves similarly to ordinary least squares for small
    residuals but reduces the influence of unusually large residuals.
    """
    lower_bounds, upper_bounds = build_parameter_bounds(
        frequency_ghz,
        fluorescence,
    )

    fit_result = least_squares(
        fun=residual_function,
        x0=initial_parameters,
        args=(frequency_ghz, fluorescence),
        bounds=(lower_bounds, upper_bounds),
        loss="soft_l1",
        f_scale=max(noise_std, 1e-4),
        max_nfev=10000,
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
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

    rmse = float(
        np.sqrt(
            np.mean(
                (fitted_signal - fluorescence) ** 2
            )
        )
    )

    return fitted_parameters, fitted_signal, rmse


def extract_sorted_peaks(
    fitted_parameters: np.ndarray,
) -> list[FittedPeak]:
    """Extract and sort fitted peaks according to center frequency."""
    peak_1 = FittedPeak(
        center_ghz=float(fitted_parameters[2]),
        depth=float(fitted_parameters[3]),
        fwhm_ghz=float(fitted_parameters[4]),
    )

    peak_2 = FittedPeak(
        center_ghz=float(fitted_parameters[5]),
        depth=float(fitted_parameters[6]),
        fwhm_ghz=float(fitted_parameters[7]),
    )

    return sorted(
        [peak_1, peak_2],
        key=lambda peak: peak.center_ghz,
    )


def save_fit_figure(
    frequency_ghz: np.ndarray,
    fluorescence: np.ndarray,
    fitted_signal: np.ndarray,
    fitted_peaks: list[FittedPeak],
    output_path: Path,
) -> None:
    """Save the fitted spectrum figure."""
    plt.figure(figsize=(9, 5))

    plt.plot(
        frequency_ghz,
        fluorescence,
        linewidth=1.0,
        alpha=0.65,
        label="Noisy spectrum",
    )

    plt.plot(
        frequency_ghz,
        fitted_signal,
        linewidth=2.2,
        label="Robust double-Lorentzian fit",
    )

    for peak_number, peak in enumerate(
        fitted_peaks,
        start=1,
    ):
        fitted_value = np.interp(
            peak.center_ghz,
            frequency_ghz,
            fitted_signal,
        )

        plt.scatter(
            peak.center_ghz,
            fitted_value,
            marker="v",
            s=90,
            zorder=5,
        )

        plt.annotate(
            (
                f"Peak {peak_number}\n"
                f"{peak.center_ghz:.6f} GHz\n"
                f"FWHM = {peak.fwhm_ghz * 1000:.2f} MHz"
            ),
            xy=(peak.center_ghz, fitted_value),
            xytext=(0, 55),
            textcoords="offset points",
            ha="center",
            arrowprops={"arrowstyle": "->"},
        )

    plt.xlabel("Microwave frequency (GHz)")
    plt.ylabel("Normalized fluorescence")
    plt.title("Robust double-Lorentzian fitting of ODMR spectrum")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()


def save_residual_figure(
    frequency_ghz: np.ndarray,
    residuals: np.ndarray,
    output_path: Path,
) -> None:
    """Save a separate residual figure."""
    plt.figure(figsize=(9, 4))

    plt.plot(
        frequency_ghz,
        residuals,
        linewidth=1.0,
    )

    plt.axhline(
        y=0.0,
        linewidth=1.0,
        linestyle="--",
    )

    plt.xlabel("Microwave frequency (GHz)")
    plt.ylabel("Residual")
    plt.title("ODMR fitting residuals")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent

    input_path = (
        project_root
        / "data"
        / "synthetic"
        / "first_synthetic_odmr.csv"
    )

    fit_figure_path = (
        project_root
        / "results"
        / "first_double_lorentzian_fit.png"
    )

    residual_figure_path = (
        project_root
        / "results"
        / "first_fit_residual.png"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input data not found: {input_path}"
        )

    data = pd.read_csv(input_path)

    frequency_ghz = data["frequency_ghz"].to_numpy(
        dtype=float
    )

    fluorescence = data["noisy_fluorescence"].to_numpy(
        dtype=float
    )

    (
        detected_indices,
        smoothed_signal,
        _,
        noise_std,
    ) = detect_odmr_dips(
        frequency_ghz,
        fluorescence,
    )

    initial_parameters = build_initial_parameters(
        frequency_ghz,
        fluorescence,
        detected_indices,
        smoothed_signal,
    )

    (
        fitted_parameters,
        fitted_signal,
        rmse,
    ) = fit_double_lorentzian(
        frequency_ghz,
        fluorescence,
        initial_parameters,
        noise_std,
    )

    fitted_peaks = extract_sorted_peaks(
        fitted_parameters
    )

    true_centers_ghz = np.array(
        [2.865, 2.878],
        dtype=float,
    )

    true_depths = np.array(
        [0.025, 0.020],
        dtype=float,
    )

    true_fwhm_ghz = np.array(
        [0.008, 0.009],
        dtype=float,
    )

    print("=" * 65)
    print("ROBUST DOUBLE-LORENTZIAN FITTING RESULT")
    print("=" * 65)

    print(
        f"Baseline level: "
        f"{fitted_parameters[0]:.8f}"
    )

    print(
        f"Baseline slope: "
        f"{fitted_parameters[1]:.8f}"
    )

    print(f"Estimated noise std: {noise_std:.8f}")
    print(f"Fitting RMSE: {rmse:.8f}")

    for index, fitted_peak in enumerate(fitted_peaks):
        center_error_mhz = (
            fitted_peak.center_ghz
            - true_centers_ghz[index]
        ) * 1000.0

        depth_error = (
            fitted_peak.depth
            - true_depths[index]
        )

        fwhm_error_mhz = (
            fitted_peak.fwhm_ghz
            - true_fwhm_ghz[index]
        ) * 1000.0

        print("-" * 65)
        print(f"Peak {index + 1}")
        print(
            f"  Center: "
            f"{fitted_peak.center_ghz:.8f} GHz"
        )
        print(
            f"  Center error: "
            f"{center_error_mhz:+.4f} MHz"
        )
        print(
            f"  Depth: "
            f"{fitted_peak.depth:.8f}"
        )
        print(
            f"  Depth error: "
            f"{depth_error:+.8f}"
        )
        print(
            f"  FWHM: "
            f"{fitted_peak.fwhm_ghz * 1000:.4f} MHz"
        )
        print(
            f"  FWHM error: "
            f"{fwhm_error_mhz:+.4f} MHz"
        )

    residuals = fluorescence - fitted_signal

    save_fit_figure(
        frequency_ghz,
        fluorescence,
        fitted_signal,
        fitted_peaks,
        fit_figure_path,
    )

    save_residual_figure(
        frequency_ghz,
        residuals,
        residual_figure_path,
    )

    print("-" * 65)
    print(f"Fit figure saved to: {fit_figure_path}")
    print(
        f"Residual figure saved to: "
        f"{residual_figure_path}"
    )


if __name__ == "__main__":
    main()