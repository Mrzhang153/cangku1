from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ODMRPeak:
    """Parameters of one Lorentzian ODMR fluorescence dip."""

    center_ghz: float
    depth: float
    fwhm_ghz: float


def lorentzian_dip(
    frequency_ghz: np.ndarray,
    peak: ODMRPeak,
) -> np.ndarray:
    """
    Calculate one Lorentzian ODMR dip.

    Parameters
    ----------
    frequency_ghz:
        Microwave frequency axis in GHz.
    peak:
        Center frequency, dip depth, and full width at half maximum.

    Returns
    -------
    np.ndarray
        Positive Lorentzian dip profile. It is later subtracted
        from the fluorescence baseline.
    """
    if peak.depth <= 0:
        raise ValueError("Peak depth must be positive.")

    if peak.fwhm_ghz <= 0:
        raise ValueError("Peak FWHM must be positive.")

    normalized_offset = (
        2.0 * (frequency_ghz - peak.center_ghz) / peak.fwhm_ghz
    )

    return peak.depth / (1.0 + normalized_offset**2)


def generate_odmr_spectrum(
    frequency_ghz: np.ndarray,
    peaks: list[ODMRPeak],
    baseline_level: float = 1.0,
    baseline_slope: float = 0.0,
    noise_std: float = 0.001,
    random_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic continuous-wave ODMR spectrum.

    Returns both the noise-free signal and noisy measured signal.
    """
    if frequency_ghz.ndim != 1:
        raise ValueError("Frequency axis must be one-dimensional.")

    if frequency_ghz.size < 10:
        raise ValueError("Frequency axis contains too few points.")

    if noise_std < 0:
        raise ValueError("Noise standard deviation cannot be negative.")

    frequency_center = float(np.mean(frequency_ghz))

    clean_signal = (
        baseline_level
        + baseline_slope * (frequency_ghz - frequency_center)
    )

    for peak in peaks:
        clean_signal = clean_signal - lorentzian_dip(
            frequency_ghz,
            peak,
        )

    random_generator = np.random.default_rng(random_seed)
    noise = random_generator.normal(
        loc=0.0,
        scale=noise_std,
        size=frequency_ghz.shape,
    )

    noisy_signal = clean_signal + noise
    return clean_signal, noisy_signal


def save_results(
    frequency_ghz: np.ndarray,
    clean_signal: np.ndarray,
    noisy_signal: np.ndarray,
) -> None:
    """Save the generated spectrum as CSV and PNG files."""
    project_root = Path(__file__).resolve().parent.parent

    data_directory = project_root / "data" / "synthetic"
    results_directory = project_root / "results"

    data_directory.mkdir(parents=True, exist_ok=True)
    results_directory.mkdir(parents=True, exist_ok=True)

    output_table = pd.DataFrame(
        {
            "frequency_ghz": frequency_ghz,
            "clean_fluorescence": clean_signal,
            "noisy_fluorescence": noisy_signal,
        }
    )

    csv_path = data_directory / "first_synthetic_odmr.csv"
    figure_path = results_directory / "first_synthetic_odmr.png"

    output_table.to_csv(csv_path, index=False)

    plt.figure(figsize=(9, 5))
    plt.plot(
        frequency_ghz,
        noisy_signal,
        linewidth=1.0,
        label="Noisy spectrum",
    )
    plt.plot(
        frequency_ghz,
        clean_signal,
        linewidth=2.0,
        label="Noise-free spectrum",
    )

    plt.xlabel("Microwave frequency (GHz)")
    plt.ylabel("Normalized fluorescence")
    plt.title("Synthetic two-peak NV-center ODMR spectrum")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_path, dpi=300)
    plt.show()

    print(f"CSV saved to: {csv_path}")
    print(f"Figure saved to: {figure_path}")


def main() -> None:
    """Generate and display the first synthetic ODMR spectrum."""
    frequency_ghz = np.linspace(
        start=2.82,
        stop=2.92,
        num=501,
    )

    peaks = [
        ODMRPeak(
            center_ghz=2.865,
            depth=0.025,
            fwhm_ghz=0.008,
        ),
        ODMRPeak(
            center_ghz=2.878,
            depth=0.020,
            fwhm_ghz=0.009,
        ),
    ]

    clean_signal, noisy_signal = generate_odmr_spectrum(
        frequency_ghz=frequency_ghz,
        peaks=peaks,
        baseline_level=1.0,
        baseline_slope=0.02,
        noise_std=0.0015,
        random_seed=42,
    )

    save_results(
        frequency_ghz=frequency_ghz,
        clean_signal=clean_signal,
        noisy_signal=noisy_signal,
    )


if __name__ == "__main__":
    main()