from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter


def estimate_noise_std(
    measured_signal: np.ndarray,
    smoothed_signal: np.ndarray,
) -> float:
    """
    Estimate noise standard deviation using the median absolute deviation.

    This method is less sensitive to occasional abnormal points than
    ordinary standard deviation.
    """
    residual = measured_signal - smoothed_signal
    residual_median = np.median(residual)

    median_absolute_deviation = np.median(
        np.abs(residual - residual_median)
    )

    noise_std = 1.4826 * median_absolute_deviation
    return float(noise_std)


def detect_odmr_dips(
    frequency_ghz: np.ndarray,
    fluorescence: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict, float]:
    """
    Detect downward ODMR resonance dips.

    Returns
    -------
    detected_indices:
        Array indices of detected dips.
    smoothed_signal:
        Savitzky-Golay smoothed spectrum.
    peak_properties:
        Properties returned by scipy.signal.find_peaks.
    noise_std:
        Estimated noise standard deviation.
    """
    if frequency_ghz.ndim != 1 or fluorescence.ndim != 1:
        raise ValueError("Input arrays must be one-dimensional.")

    if frequency_ghz.size != fluorescence.size:
        raise ValueError(
            "Frequency and fluorescence arrays must have equal lengths."
        )

    # Smooth random fluctuations while retaining the resonance shape.
    smoothed_signal = savgol_filter(
        fluorescence,
        window_length=31,
        polyorder=3,
    )

    noise_std = estimate_noise_std(
        measured_signal=fluorescence,
        smoothed_signal=smoothed_signal,
    )

    # A conservative threshold to reject noise-induced false peaks.
    minimum_prominence = max(
        4.0 * noise_std,
        0.001,
    )

    # ODMR resonances point downward. Multiplying by -1 converts
    # fluorescence dips into ordinary upward peaks.
    inverted_signal = -smoothed_signal

    detected_indices, peak_properties = find_peaks(
        inverted_signal,
        prominence=minimum_prominence,
        distance=30,
        width=5,
    )

    return (
        detected_indices,
        smoothed_signal,
        peak_properties,
        noise_std,
    )


def calculate_detection_errors(
    detected_centers_ghz: np.ndarray,
    true_centers_ghz: np.ndarray,
) -> np.ndarray | None:
    """
    Match sorted detected peaks with sorted true peaks.

    This simple matching method is sufficient for the first two-peak test.
    """
    if detected_centers_ghz.size != true_centers_ghz.size:
        return None

    detected_sorted = np.sort(detected_centers_ghz)
    true_sorted = np.sort(true_centers_ghz)

    # Convert GHz error into MHz.
    errors_mhz = (
        detected_sorted - true_sorted
    ) * 1000.0

    return errors_mhz


def plot_detection_results(
    frequency_ghz: np.ndarray,
    fluorescence: np.ndarray,
    smoothed_signal: np.ndarray,
    detected_indices: np.ndarray,
    output_path: Path,
) -> None:
    """Plot and save the automatic dip-detection result."""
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
        smoothed_signal,
        linewidth=2.0,
        label="Smoothed spectrum",
    )

    plt.scatter(
        frequency_ghz[detected_indices],
        smoothed_signal[detected_indices],
        marker="v",
        s=90,
        zorder=5,
        label="Detected ODMR dips",
    )

    for peak_number, index in enumerate(
        detected_indices,
        start=1,
    ):
        center = frequency_ghz[index]

        plt.annotate(
            f"Peak {peak_number}\n{center:.6f} GHz",
            xy=(center, smoothed_signal[index]),
            xytext=(0, -48),
            textcoords="offset points",
            ha="center",
            arrowprops={"arrowstyle": "->"},
        )

    plt.xlabel("Microwave frequency (GHz)")
    plt.ylabel("Normalized fluorescence")
    plt.title("Automatic detection of ODMR resonance dips")
    plt.legend()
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

    output_path = (
        project_root
        / "results"
        / "first_peak_detection.png"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input data not found: {input_path}\n"
            "Please run simulation.py first."
        )

    data = pd.read_csv(input_path)

    required_columns = {
        "frequency_ghz",
        "noisy_fluorescence",
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"CSV is missing columns: {sorted(missing_columns)}"
        )

    frequency_ghz = data["frequency_ghz"].to_numpy(
        dtype=float
    )

    fluorescence = data["noisy_fluorescence"].to_numpy(
        dtype=float
    )

    (
        detected_indices,
        smoothed_signal,
        peak_properties,
        noise_std,
    ) = detect_odmr_dips(
        frequency_ghz=frequency_ghz,
        fluorescence=fluorescence,
    )

    detected_centers_ghz = frequency_ghz[
        detected_indices
    ]

    # Ground-truth values used in simulation.py.
    true_centers_ghz = np.array(
        [2.865, 2.878],
        dtype=float,
    )

    print("=" * 55)
    print("ODMR AUTOMATIC PEAK-DETECTION RESULT")
    print("=" * 55)
    print(f"Estimated noise standard deviation: {noise_std:.6f}")
    print(f"Number of detected dips: {len(detected_indices)}")

    for peak_number, index in enumerate(
        detected_indices,
        start=1,
    ):
        center_ghz = frequency_ghz[index]
        prominence = peak_properties["prominences"][
            peak_number - 1
        ]

        print(
            f"Peak {peak_number}: "
            f"center = {center_ghz:.6f} GHz, "
            f"prominence = {prominence:.6f}"
        )

    errors_mhz = calculate_detection_errors(
        detected_centers_ghz=detected_centers_ghz,
        true_centers_ghz=true_centers_ghz,
    )

    if errors_mhz is None:
        print(
            "\nThe detected peak count does not match the true "
            "peak count, so errors were not calculated."
        )
    else:
        print("\nPeak-position errors:")

        for peak_number, error_mhz in enumerate(
            errors_mhz,
            start=1,
        ):
            print(
                f"Peak {peak_number}: "
                f"{error_mhz:+.3f} MHz"
            )

        mean_absolute_error_mhz = np.mean(
            np.abs(errors_mhz)
        )

        print(
            f"Mean absolute error: "
            f"{mean_absolute_error_mhz:.3f} MHz"
        )

    plot_detection_results(
        frequency_ghz=frequency_ghz,
        fluorescence=fluorescence,
        smoothed_signal=smoothed_signal,
        detected_indices=detected_indices,
        output_path=output_path,
    )

    print(f"\nDetection figure saved to: {output_path}")


if __name__ == "__main__":
    main()