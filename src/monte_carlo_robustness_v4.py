from __future__ import annotations

import warnings
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import find_peaks, peak_widths, savgol_filter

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
# 1. True synthetic ODMR parameters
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
# 2. Monte Carlo settings
# ============================================================

OUTLIER_RATIOS = np.array(
    [0.00, 0.01, 0.03, 0.05, 0.08, 0.10],
    dtype=float,
)

# Start with 50.
# After confirming that V4 works correctly, change it to 200.
REPETITIONS = 50

NOISE_STD = 0.0015
OUTLIER_AMPLITUDE = 0.025
MASTER_RANDOM_SEED = 20260614


# ============================================================
# 3. Physical-validity criteria
# ============================================================

CENTER_ERROR_LIMIT_MHZ = 0.5
FWHM_ERROR_LIMIT_MHZ = 2.0
RELATIVE_DEPTH_ERROR_LIMIT = 0.30

CATASTROPHIC_CENTER_ERROR_MHZ = 2.0


# ============================================================
# 4. V4 preprocessing and multi-start settings
# ============================================================

HAMPEL_WINDOW_RADIUS = 5
HAMPEL_SIGMA_THRESHOLD = 4.5
HAMPEL_PASSES = 2

SAVGOL_WINDOW_LENGTH = 31
SAVGOL_POLYORDER = 3

MAX_CANDIDATES = 6
MAX_CANDIDATE_PAIRS = 6

MIN_CANDIDATE_DISTANCE_POINTS = 10
CANDIDATE_MERGE_DISTANCE_POINTS = 5

MIN_PAIR_SEPARATION_GHZ = 0.0015

WIDTH_SCALES = (0.80, 1.20)

MIN_INITIAL_DEPTH = 0.001
DEFAULT_INITIAL_FWHM_GHZ = 0.008

METHOD_OLS = "Baseline ordinary least squares"
METHOD_SOFT_L1 = "Baseline Soft-L1"
METHOD_V4 = "V4 Hampel + multi-start Soft-L1"


def robust_mad_scale(
    values: np.ndarray,
) -> float:
    """
    Estimate standard deviation with the median absolute deviation.
    """
    values = np.asarray(values, dtype=float)

    if values.size == 0:
        return 0.0

    value_median = float(np.median(values))

    mad = float(
        np.median(
            np.abs(values - value_median)
        )
    )

    return 1.4826 * mad


def estimate_noise_from_differences(
    signal: np.ndarray,
) -> float:
    """
    Estimate point noise from first differences.

    For independent Gaussian noise, the standard deviation of the
    first difference is approximately sqrt(2) times the original
    noise standard deviation.
    """
    differences = np.diff(signal)

    difference_scale = robust_mad_scale(
        differences
    )

    noise_std = (
        difference_scale / np.sqrt(2.0)
    )

    return float(
        max(noise_std, 1e-6)
    )


def hampel_filter(
    signal: np.ndarray,
    window_radius: int = HAMPEL_WINDOW_RADIUS,
    sigma_threshold: float = HAMPEL_SIGMA_THRESHOLD,
    passes: int = HAMPEL_PASSES,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Detect and replace impulsive outliers using an iterative
    Hampel filter.

    Flagged points are replaced by their local median.

    Returns
    -------
    cleaned_signal:
        Signal after Hampel filtering.
    flagged_mask:
        Boolean mask of all points flagged during any pass.
    """
    if signal.ndim != 1:
        raise ValueError(
            "Hampel filter input must be one-dimensional."
        )

    if window_radius < 1:
        raise ValueError(
            "Hampel window radius must be at least 1."
        )

    if sigma_threshold <= 0:
        raise ValueError(
            "Hampel sigma threshold must be positive."
        )

    cleaned_signal = signal.astype(
        float,
        copy=True,
    )

    all_flagged = np.zeros(
        signal.size,
        dtype=bool,
    )

    for _ in range(passes):
        global_noise_floor = (
            estimate_noise_from_differences(
                cleaned_signal
            )
        )

        local_medians = np.empty_like(
            cleaned_signal
        )

        local_scales = np.empty_like(
            cleaned_signal
        )

        for index in range(cleaned_signal.size):
            left = max(
                0,
                index - window_radius,
            )

            right = min(
                cleaned_signal.size,
                index + window_radius + 1,
            )

            local_window = cleaned_signal[
                left:right
            ]

            local_median = float(
                np.median(local_window)
            )

            local_scale = robust_mad_scale(
                local_window
            )

            local_medians[index] = (
                local_median
            )

            local_scales[index] = max(
                local_scale,
                global_noise_floor,
                1e-5,
            )

        deviations = np.abs(
            cleaned_signal - local_medians
        )

        current_flagged = (
            deviations
            > sigma_threshold * local_scales
        )

        all_flagged |= current_flagged

        if not np.any(current_flagged):
            break

        cleaned_signal[current_flagged] = (
            local_medians[current_flagged]
        )

    return cleaned_signal, all_flagged


def estimate_linear_baseline(
    frequency_ghz: np.ndarray,
    fluorescence: np.ndarray,
) -> tuple[float, float]:
    """
    Estimate a linear baseline from points at both spectral edges.
    """
    number_of_points = frequency_ghz.size
    edge_count = max(
        20,
        int(0.15 * number_of_points),
    )

    edge_indices = np.concatenate(
        (
            np.arange(edge_count),
            np.arange(
                number_of_points - edge_count,
                number_of_points,
            ),
        )
    )

    frequency_center = float(
        np.mean(frequency_ghz)
    )

    centered_frequency = (
        frequency_ghz - frequency_center
    )

    slope, level = np.polyfit(
        centered_frequency[edge_indices],
        fluorescence[edge_indices],
        deg=1,
    )

    return float(level), float(slope)


def build_baseline_curve(
    frequency_ghz: np.ndarray,
    baseline_level: float,
    baseline_slope: float,
) -> np.ndarray:
    """
    Build the fitted linear baseline over the frequency axis.
    """
    frequency_center = float(
        np.mean(frequency_ghz)
    )

    return (
        baseline_level
        + baseline_slope
        * (frequency_ghz - frequency_center)
    )


def preprocess_v4(
    frequency_ghz: np.ndarray,
    contaminated_signal: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
]:
    """
    Run V4 preprocessing:
    Hampel filtering, smoothing, baseline estimation, and detrending.

    Returns
    -------
    cleaned_signal:
        Signal after Hampel filtering.
    smoothed_signal:
        Smoothed cleaned signal.
    dip_signal:
        Positive resonance-dip representation.
    estimated_noise_std:
        Robustly estimated noise standard deviation.
    hampel_mask:
        Points marked as outliers by the Hampel filter.
    """
    cleaned_signal, hampel_mask = (
        hampel_filter(
            contaminated_signal
        )
    )

    smoothed_signal = savgol_filter(
        cleaned_signal,
        window_length=SAVGOL_WINDOW_LENGTH,
        polyorder=SAVGOL_POLYORDER,
    )

    residual = (
        cleaned_signal - smoothed_signal
    )

    estimated_noise_std = robust_mad_scale(
        residual
    )

    estimated_noise_std = float(
        max(
            estimated_noise_std,
            estimate_noise_from_differences(
                cleaned_signal
            ),
            1e-5,
        )
    )

    baseline_level, baseline_slope = (
        estimate_linear_baseline(
            frequency_ghz,
            cleaned_signal,
        )
    )

    baseline_curve = build_baseline_curve(
        frequency_ghz,
        baseline_level,
        baseline_slope,
    )

    # ODMR dips become positive peaks.
    dip_signal = (
        baseline_curve - smoothed_signal
    )

    return (
        cleaned_signal,
        smoothed_signal,
        dip_signal,
        estimated_noise_std,
        hampel_mask,
    )


def merge_candidate_indices(
    candidate_scores: dict[int, float],
) -> list[int]:
    """
    Merge nearly duplicated candidates while retaining the stronger one.
    """
    sorted_candidates = sorted(
        candidate_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    selected: list[int] = []

    for candidate_index, _ in sorted_candidates:
        is_duplicate = any(
            abs(candidate_index - selected_index)
            < CANDIDATE_MERGE_DISTANCE_POINTS
            for selected_index in selected
        )

        if is_duplicate:
            continue

        selected.append(candidate_index)

        if len(selected) >= MAX_CANDIDATES:
            break

    return sorted(selected)


def collect_peak_candidates(
    dip_signal: np.ndarray,
    estimated_noise_std: float,
) -> np.ndarray:
    """
    Collect candidate resonance positions using several prominence
    thresholds and a fallback local-maximum strategy.
    """
    candidate_scores: dict[int, float] = {}

    prominence_thresholds = [
        max(
            3.0 * estimated_noise_std,
            0.0008,
        ),
        max(
            2.0 * estimated_noise_std,
            0.0005,
        ),
        max(
            1.2 * estimated_noise_std,
            0.0003,
        ),
    ]

    for prominence_threshold in prominence_thresholds:
        indices, properties = find_peaks(
            dip_signal,
            prominence=prominence_threshold,
            distance=MIN_CANDIDATE_DISTANCE_POINTS,
            width=2,
        )

        prominences = properties.get(
            "prominences",
            np.zeros(indices.size),
        )

        for index, prominence in zip(
            indices,
            prominences,
        ):
            score = float(
                max(
                    prominence,
                    dip_signal[index],
                )
            )

            previous_score = candidate_scores.get(
                int(index),
                -np.inf,
            )

            candidate_scores[int(index)] = max(
                previous_score,
                score,
            )

    # Fallback: collect strong local maxima even when their prominence
    # does not pass the predefined thresholds.
    fallback_indices, _ = find_peaks(
        dip_signal,
        distance=MIN_CANDIDATE_DISTANCE_POINTS,
    )

    fallback_sorted = sorted(
        fallback_indices,
        key=lambda index: dip_signal[index],
        reverse=True,
    )

    for index in fallback_sorted[:12]:
        candidate_scores[int(index)] = max(
            candidate_scores.get(
                int(index),
                -np.inf,
            ),
            float(dip_signal[index]),
        )

    selected = merge_candidate_indices(
        candidate_scores
    )

    # Final fallback: use separated high-valued points.
    if len(selected) < 2:
        sorted_all_indices = np.argsort(
            dip_signal
        )[::-1]

        for index in sorted_all_indices:
            index = int(index)

            separated = all(
                abs(index - selected_index)
                >= MIN_CANDIDATE_DISTANCE_POINTS
                for selected_index in selected
            )

            if not separated:
                continue

            selected.append(index)

            if len(selected) >= 2:
                break

    selected = sorted(
        selected,
        key=lambda index: dip_signal[index],
        reverse=True,
    )[:MAX_CANDIDATES]

    return np.array(
        sorted(selected),
        dtype=int,
    )


def rank_candidate_pairs(
    frequency_ghz: np.ndarray,
    dip_signal: np.ndarray,
    candidate_indices: np.ndarray,
) -> list[tuple[int, int]]:
    """
    Rank candidate peak pairs using their combined dip strength.
    """
    ranked_pairs: list[
        tuple[float, int, int]
    ] = []

    for first_index, second_index in combinations(
        candidate_indices,
        2,
    ):
        separation = abs(
            frequency_ghz[second_index]
            - frequency_ghz[first_index]
        )

        if separation < MIN_PAIR_SEPARATION_GHZ:
            continue

        pair_score = float(
            dip_signal[first_index]
            + dip_signal[second_index]
        )

        ranked_pairs.append(
            (
                pair_score,
                int(first_index),
                int(second_index),
            )
        )

    ranked_pairs.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    return [
        (
            min(first_index, second_index),
            max(first_index, second_index),
        )
        for _, first_index, second_index
        in ranked_pairs[:MAX_CANDIDATE_PAIRS]
    ]


def estimate_candidate_fwhm(
    frequency_ghz: np.ndarray,
    dip_signal: np.ndarray,
    candidate_index: int,
) -> float:
    """
    Estimate candidate FWHM from the detrended positive dip signal.
    """
    frequency_step = float(
        np.median(
            np.diff(frequency_ghz)
        )
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore"
            )

            width_result = peak_widths(
                dip_signal,
                [candidate_index],
                rel_height=0.5,
            )

        width_samples = float(
            width_result[0][0]
        )

        estimated_fwhm = (
            width_samples * frequency_step
        )

    except Exception:
        estimated_fwhm = (
            DEFAULT_INITIAL_FWHM_GHZ
        )

    return float(
        np.clip(
            estimated_fwhm,
            0.002,
            0.020,
        )
    )


def build_v4_initial_parameters(
    frequency_ghz: np.ndarray,
    cleaned_signal: np.ndarray,
    smoothed_signal: np.ndarray,
    dip_signal: np.ndarray,
    candidate_pair: tuple[int, int],
    width_scale: float,
) -> np.ndarray:
    """
    Build one V4 initial parameter vector from a candidate peak pair.
    """
    baseline_level, baseline_slope = (
        estimate_linear_baseline(
            frequency_ghz,
            cleaned_signal,
        )
    )

    frequency_center = float(
        np.mean(frequency_ghz)
    )

    peak_values: list[float] = []

    for candidate_index in candidate_pair:
        candidate_center = float(
            frequency_ghz[candidate_index]
        )

        local_baseline = (
            baseline_level
            + baseline_slope
            * (
                candidate_center
                - frequency_center
            )
        )

        candidate_depth = max(
            local_baseline
            - float(
                smoothed_signal[
                    candidate_index
                ]
            ),
            float(
                dip_signal[candidate_index]
            ),
            MIN_INITIAL_DEPTH,
        )

        candidate_depth = float(
            np.clip(
                candidate_depth,
                0.0005,
                0.10,
            )
        )

        candidate_fwhm = (
            estimate_candidate_fwhm(
                frequency_ghz,
                dip_signal,
                candidate_index,
            )
            * width_scale
        )

        candidate_fwhm = float(
            np.clip(
                candidate_fwhm,
                0.001,
                0.030,
            )
        )

        peak_values.extend(
            [
                candidate_center,
                candidate_depth,
                candidate_fwhm,
            ]
        )

    return np.array(
        [
            baseline_level,
            baseline_slope,
            *peak_values,
        ],
        dtype=float,
    )


def fit_with_selected_loss(
    frequency_ghz: np.ndarray,
    measured_signal: np.ndarray,
    initial_parameters: np.ndarray,
    estimated_noise_std: float,
    loss_name: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    object,
]:
    """
    Run one bounded nonlinear fit.
    """
    lower_bounds, upper_bounds = (
        build_parameter_bounds(
            frequency_ghz,
            measured_signal,
        )
    )

    epsilon = 1e-10

    clipped_initial = np.clip(
        initial_parameters,
        lower_bounds + epsilon,
        upper_bounds - epsilon,
    )

    fit_result = least_squares(
        fun=residual_function,
        x0=clipped_initial,
        args=(
            frequency_ghz,
            measured_signal,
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
            fit_result.message
        )

    fitted_parameters = fit_result.x

    fitted_signal = double_lorentzian_model(
        frequency_ghz,
        fitted_parameters,
    )

    return (
        fitted_parameters,
        fitted_signal,
        fit_result,
    )


def run_baseline_pipeline(
    frequency_ghz: np.ndarray,
    contaminated_signal: np.ndarray,
    loss_name: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[str, float | int],
]:
    """
    Run the V3-style baseline pipeline.

    Peak detection must return exactly two candidates.
    """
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

    (
        fitted_parameters,
        fitted_signal,
        _,
    ) = fit_with_selected_loss(
        frequency_ghz,
        contaminated_signal,
        initial_parameters,
        estimated_noise_std,
        loss_name,
    )

    diagnostics = {
        "detected_candidate_count": int(
            detected_indices.size
        ),
        "hampel_flagged_count": 0,
        "candidate_pair_count": 1,
        "multi_start_attempts": 1,
        "successful_multi_starts": 1,
    }

    return (
        fitted_parameters,
        fitted_signal,
        diagnostics,
    )


def run_v4_pipeline(
    frequency_ghz: np.ndarray,
    contaminated_signal: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[str, float | int],
]:
    """
    Run the V4 Hampel-filtered multi-start robust pipeline.
    """
    (
        cleaned_signal,
        smoothed_signal,
        dip_signal,
        estimated_noise_std,
        hampel_mask,
    ) = preprocess_v4(
        frequency_ghz,
        contaminated_signal,
    )

    candidate_indices = (
        collect_peak_candidates(
            dip_signal,
            estimated_noise_std,
        )
    )

    if candidate_indices.size < 2:
        raise RuntimeError(
            "V4 found fewer than two peak candidates."
        )

    candidate_pairs = rank_candidate_pairs(
        frequency_ghz,
        dip_signal,
        candidate_indices,
    )

    if len(candidate_pairs) == 0:
        raise RuntimeError(
            "V4 could not construct any valid candidate pair."
        )

    best_score = np.inf
    best_parameters: np.ndarray | None = None
    best_signal: np.ndarray | None = None

    attempted_starts = 0
    successful_starts = 0

    for candidate_pair in candidate_pairs:
        for width_scale in WIDTH_SCALES:
            attempted_starts += 1

            initial_parameters = (
                build_v4_initial_parameters(
                    frequency_ghz,
                    cleaned_signal,
                    smoothed_signal,
                    dip_signal,
                    candidate_pair,
                    width_scale,
                )
            )

            try:
                (
                    fitted_parameters,
                    fitted_signal,
                    fit_result,
                ) = fit_with_selected_loss(
                    frequency_ghz,
                    contaminated_signal,
                    initial_parameters,
                    estimated_noise_std,
                    loss_name="soft_l1",
                )

            except Exception:
                continue

            successful_starts += 1

            fitted_peaks = extract_sorted_peaks(
                fitted_parameters
            )

            fitted_separation = (
                fitted_peaks[1].center_ghz
                - fitted_peaks[0].center_ghz
            )

            if (
                fitted_separation
                < MIN_PAIR_SEPARATION_GHZ
            ):
                continue

            robust_rmse_like = float(
                np.sqrt(
                    2.0
                    * fit_result.cost
                    / frequency_ghz.size
                )
            )

            cleaned_model_rmse = float(
                np.sqrt(
                    np.mean(
                        (
                            fitted_signal
                            - cleaned_signal
                        ) ** 2
                    )
                )
            )

            # Same model complexity for every start.
            # The score combines robust fit quality on the original
            # spectrum and consistency with the Hampel-cleaned signal.
            selection_score = (
                robust_rmse_like
                + 0.50 * cleaned_model_rmse
            )

            if selection_score < best_score:
                best_score = selection_score
                best_parameters = (
                    fitted_parameters
                )
                best_signal = fitted_signal

    if (
        best_parameters is None
        or best_signal is None
    ):
        raise RuntimeError(
            "All V4 multi-start fitting attempts failed."
        )

    diagnostics = {
        "detected_candidate_count": int(
            candidate_indices.size
        ),
        "hampel_flagged_count": int(
            np.sum(hampel_mask)
        ),
        "candidate_pair_count": int(
            len(candidate_pairs)
        ),
        "multi_start_attempts": int(
            attempted_starts
        ),
        "successful_multi_starts": int(
            successful_starts
        ),
    }

    return (
        best_parameters,
        best_signal,
        diagnostics,
    )


def inject_random_outliers(
    original_signal: np.ndarray,
    outlier_ratio: float,
    outlier_amplitude: float,
    random_generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inject random impulsive outliers.
    """
    contaminated_signal = (
        original_signal.copy()
    )

    number_of_points = (
        contaminated_signal.size
    )

    number_of_outliers = int(
        round(
            number_of_points
            * outlier_ratio
        )
    )

    if number_of_outliers == 0:
        return (
            contaminated_signal,
            np.array([], dtype=int),
        )

    outlier_indices = (
        random_generator.choice(
            number_of_points,
            size=number_of_outliers,
            replace=False,
        )
    )

    signs = random_generator.choice(
        np.array([-1.0, 1.0]),
        size=number_of_outliers,
    )

    magnitude_factors = (
        random_generator.uniform(
            low=0.7,
            high=1.3,
            size=number_of_outliers,
        )
    )

    contaminated_signal[
        outlier_indices
    ] += (
        signs
        * outlier_amplitude
        * magnitude_factors
    )

    return (
        contaminated_signal,
        outlier_indices,
    )


def generate_one_spectrum(
    random_generator: np.random.Generator,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Generate one independent noisy two-peak ODMR spectrum.
    """
    frequency_ghz = np.linspace(
        2.82,
        2.92,
        501,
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
            0,
            2**31 - 1,
        )
    )

    clean_signal, noisy_signal = (
        generate_odmr_spectrum(
            frequency_ghz=frequency_ghz,
            peaks=peaks,
            baseline_level=1.0,
            baseline_slope=0.02,
            noise_std=NOISE_STD,
            random_seed=simulation_seed,
        )
    )

    return (
        frequency_ghz,
        clean_signal,
        noisy_signal,
    )


def calculate_trial_metrics(
    fitted_parameters: np.ndarray,
    fitted_signal: np.ndarray,
    clean_signal: np.ndarray,
    contaminated_signal: np.ndarray,
    outlier_indices: np.ndarray,
) -> dict[str, float | bool]:
    """
    Calculate physical-parameter and model errors.
    """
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

    relative_depth_errors = (
        np.abs(depth_errors)
        / TRUE_DEPTHS
    )

    max_center_error = float(
        np.max(
            np.abs(center_errors_mhz)
        )
    )

    max_fwhm_error = float(
        np.max(
            np.abs(fwhm_errors_mhz)
        )
    )

    max_relative_depth_error = float(
        np.max(
            relative_depth_errors
        )
    )

    physical_valid = bool(
        max_center_error
        <= CENTER_ERROR_LIMIT_MHZ
        and max_fwhm_error
        <= FWHM_ERROR_LIMIT_MHZ
        and max_relative_depth_error
        <= RELATIVE_DEPTH_ERROR_LIMIT
    )

    catastrophic_fit = bool(
        max_center_error
        > CATASTROPHIC_CENTER_ERROR_MHZ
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
                    - contaminated_signal[
                        inlier_mask
                    ]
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
        "max_center_abs_error_mhz": (
            max_center_error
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
        "max_fwhm_abs_error_mhz": (
            max_fwhm_error
        ),
        "depth_mae": float(
            np.mean(
                np.abs(depth_errors)
            )
        ),
        "max_relative_depth_error": (
            max_relative_depth_error
        ),
        "model_rmse_vs_clean": (
            model_rmse_vs_clean
        ),
        "inlier_rmse": inlier_rmse,
        "all_point_rmse": all_point_rmse,
        "physical_valid": physical_valid,
        "catastrophic_fit": (
            catastrophic_fit
        ),
    }


def create_failure_row(
    base_information: dict,
    method_name: str,
    error: Exception,
) -> dict:
    """
    Create one failed-pipeline result record.
    """
    return {
        **base_information,
        "method": method_name,
        "success": False,
        "physical_valid": False,
        "catastrophic_fit": False,
        "error_message": str(error),
        "detected_candidate_count": np.nan,
        "hampel_flagged_count": np.nan,
        "candidate_pair_count": np.nan,
        "multi_start_attempts": np.nan,
        "successful_multi_starts": np.nan,
    }


def run_one_trial(
    outlier_ratio: float,
    repetition: int,
    random_generator: np.random.Generator,
) -> list[dict]:
    """
    Run all three pipelines on exactly the same synthetic spectrum.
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
        "outlier_ratio": float(
            outlier_ratio
        ),
        "outlier_percent": float(
            100.0 * outlier_ratio
        ),
        "repetition": int(
            repetition
        ),
        "number_of_outliers": int(
            outlier_indices.size
        ),
        "noise_std_true": float(
            NOISE_STD
        ),
        "outlier_amplitude": float(
            OUTLIER_AMPLITUDE
        ),
    }

    method_runners = [
        (
            METHOD_OLS,
            lambda: run_baseline_pipeline(
                frequency_ghz,
                contaminated_signal,
                loss_name="linear",
            ),
        ),
        (
            METHOD_SOFT_L1,
            lambda: run_baseline_pipeline(
                frequency_ghz,
                contaminated_signal,
                loss_name="soft_l1",
            ),
        ),
        (
            METHOD_V4,
            lambda: run_v4_pipeline(
                frequency_ghz,
                contaminated_signal,
            ),
        ),
    ]

    trial_rows: list[dict] = []

    for method_name, runner in method_runners:
        try:
            (
                fitted_parameters,
                fitted_signal,
                diagnostics,
            ) = runner()

            metrics = calculate_trial_metrics(
                fitted_parameters,
                fitted_signal,
                clean_signal,
                contaminated_signal,
                outlier_indices,
            )

            trial_rows.append(
                {
                    **base_information,
                    "method": method_name,
                    "success": True,
                    "error_message": "",
                    **diagnostics,
                    **metrics,
                }
            )

        except Exception as error:
            trial_rows.append(
                create_failure_row(
                    base_information,
                    method_name,
                    error,
                )
            )

    return trial_rows


def create_summary_table(
    raw_results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate Monte Carlo results.
    """
    grouping_columns = [
        "outlier_ratio",
        "outlier_percent",
        "method",
    ]

    attempted = (
        raw_results
        .groupby(grouping_columns)
        .size()
        .reset_index(
            name="attempted_trials"
        )
    )

    successful = (
        raw_results
        .groupby(grouping_columns)["success"]
        .sum()
        .reset_index(
            name="successful_trials"
        )
    )

    physically_valid = (
        raw_results
        .groupby(
            grouping_columns
        )["physical_valid"]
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
            center_mae_p90_mhz=(
                "center_mae_mhz",
                lambda values: float(
                    np.quantile(
                        values,
                        0.90,
                    )
                ),
            ),
            fwhm_mae_mean_mhz=(
                "fwhm_mae_mhz",
                "mean",
            ),
            depth_mae_mean=(
                "depth_mae",
                "mean",
            ),
            model_rmse_mean=(
                "model_rmse_vs_clean",
                "mean",
            ),
            inlier_rmse_mean=(
                "inlier_rmse",
                "mean",
            ),
            all_point_rmse_mean=(
                "all_point_rmse",
                "mean",
            ),
            catastrophic_trials=(
                "catastrophic_fit",
                "sum",
            ),
            detected_candidate_count_mean=(
                "detected_candidate_count",
                "mean",
            ),
            hampel_flagged_count_mean=(
                "hampel_flagged_count",
                "mean",
            ),
            successful_multi_starts_mean=(
                "successful_multi_starts",
                "mean",
            ),
        )
        .reset_index()
    )

    summary = attempted.merge(
        successful,
        on=grouping_columns,
        how="left",
    )

    summary = summary.merge(
        physically_valid,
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

    summary["conditional_valid_rate"] = (
        summary["physically_valid_trials"]
        / summary[
            "successful_trials"
        ].replace(0, np.nan)
    )

    summary[
        "catastrophic_rate_given_success"
    ] = (
        summary["catastrophic_trials"]
        / summary[
            "successful_trials"
        ].replace(0, np.nan)
    )

    summary["center_mae_sem_mhz"] = (
        summary["center_mae_std_mhz"]
        / np.sqrt(
            summary[
                "successful_trials"
            ].replace(0, np.nan)
        )
    )

    summary["center_mae_ci95_mhz"] = (
        1.96
        * summary["center_mae_sem_mhz"]
    )

    return summary


def plot_rate(
    summary: pd.DataFrame,
    rate_column: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    """
    Plot one pipeline-rate metric.
    """
    plt.figure(
        figsize=(9.2, 5.5)
    )

    for method_name in summary[
        "method"
    ].unique():
        method_data = summary[
            summary["method"]
            == method_name
        ].sort_values(
            "outlier_percent"
        )

        plt.plot(
            method_data[
                "outlier_percent"
            ],
            100.0
            * method_data[rate_column],
            marker="o",
            linewidth=1.8,
            label=method_name,
        )

    plt.xlabel(
        "Outlier ratio (%)"
    )
    plt.ylabel(ylabel)
    plt.ylim(0.0, 105.0)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
    )


def plot_center_error(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Plot mean peak-center MAE with approximate 95% confidence intervals.
    """
    plt.figure(
        figsize=(9.2, 5.5)
    )

    for method_name in summary[
        "method"
    ].unique():
        method_data = summary[
            summary["method"]
            == method_name
        ].sort_values(
            "outlier_percent"
        )

        plt.errorbar(
            method_data[
                "outlier_percent"
            ],
            method_data[
                "center_mae_mean_mhz"
            ],
            yerr=method_data[
                "center_mae_ci95_mhz"
            ].fillna(0.0),
            marker="o",
            capsize=4,
            linewidth=1.8,
            label=method_name,
        )

    plt.xlabel(
        "Outlier ratio (%)"
    )
    plt.ylabel(
        "Mean peak-center MAE (MHz)"
    )
    plt.title(
        "End-to-end peak-center error\n"
        "Error bars show approximate 95% confidence intervals"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
    )


def plot_center_median_and_p90(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Plot median and 90th-percentile peak-center errors.

    This is useful when a small number of catastrophic fits make the
    arithmetic mean highly unstable.
    """
    plt.figure(
        figsize=(9.2, 5.5)
    )

    for method_name in summary[
        "method"
    ].unique():
        method_data = summary[
            summary["method"]
            == method_name
        ].sort_values(
            "outlier_percent"
        )

        plt.plot(
            method_data[
                "outlier_percent"
            ],
            method_data[
                "center_mae_median_mhz"
            ],
            marker="o",
            linewidth=1.8,
            label=(
                f"{method_name} median"
            ),
        )

        plt.plot(
            method_data[
                "outlier_percent"
            ],
            method_data[
                "center_mae_p90_mhz"
            ],
            linestyle="--",
            linewidth=1.5,
            label=(
                f"{method_name} 90th percentile"
            ),
        )

    plt.xlabel(
        "Outlier ratio (%)"
    )
    plt.ylabel(
        "Peak-center MAE (MHz)"
    )
    plt.title(
        "Median and 90th-percentile peak-center errors"
    )
    plt.legend(
        fontsize=8
    )
    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
    )


def main() -> None:
    project_root = (
        Path(__file__)
        .resolve()
        .parent
        .parent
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
        / "monte_carlo_v4_raw_results.csv"
    )

    summary_path = (
        results_directory
        / "monte_carlo_v4_summary.csv"
    )

    success_rate_path = (
        results_directory
        / "monte_carlo_v4_pipeline_success_rate.png"
    )

    physical_valid_path = (
        results_directory
        / "monte_carlo_v4_physical_valid_rate.png"
    )

    conditional_valid_path = (
        results_directory
        / "monte_carlo_v4_conditional_valid_rate.png"
    )

    center_error_path = (
        results_directory
        / "monte_carlo_v4_center_error.png"
    )

    center_distribution_path = (
        results_directory
        / "monte_carlo_v4_center_median_p90.png"
    )

    random_generator = (
        np.random.default_rng(
            MASTER_RANDOM_SEED
        )
    )

    total_spectra = (
        len(OUTLIER_RATIOS)
        * REPETITIONS
    )

    completed_spectra = 0
    all_rows: list[dict] = []

    print("=" * 88)
    print(
        "MONTE CARLO ROBUST-FITTING EXPERIMENT V4"
    )
    print("=" * 88)
    print(
        f"Repetitions per condition: "
        f"{REPETITIONS}"
    )
    print(
        f"Total generated spectra: "
        f"{total_spectra}"
    )
    print(
        "Methods:"
    )
    print(
        f"  1. {METHOD_OLS}"
    )
    print(
        f"  2. {METHOD_SOFT_L1}"
    )
    print(
        f"  3. {METHOD_V4}"
    )
    print(
        f"Maximum V4 starts per spectrum: "
        f"{MAX_CANDIDATE_PAIRS * len(WIDTH_SCALES)}"
    )
    print("=" * 88)

    for outlier_ratio in OUTLIER_RATIOS:
        print(
            f"\nStarting outlier ratio: "
            f"{100.0 * outlier_ratio:.1f}%"
        )

        for repetition in range(
            REPETITIONS
        ):
            trial_rows = run_one_trial(
                outlier_ratio=float(
                    outlier_ratio
                ),
                repetition=repetition,
                random_generator=(
                    random_generator
                ),
            )

            all_rows.extend(
                trial_rows
            )

            completed_spectra += 1

            if (
                completed_spectra % 10
                == 0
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

    plot_rate(
        summary,
        rate_column="success_rate",
        ylabel=(
            "Successful end-to-end pipelines (%)"
        ),
        title=(
            "Peak-detection, initialization, and fitting success rate"
        ),
        output_path=success_rate_path,
    )

    plot_rate(
        summary,
        rate_column="physical_valid_rate",
        ylabel=(
            "End-to-end physically valid trials (%)"
        ),
        title=(
            "End-to-end physical-validity rate"
        ),
        output_path=physical_valid_path,
    )

    plot_rate(
        summary,
        rate_column="conditional_valid_rate",
        ylabel=(
            "Physically valid trials among successful pipelines (%)"
        ),
        title=(
            "Conditional physical-validity rate"
        ),
        output_path=conditional_valid_path,
    )

    plot_center_error(
        summary,
        center_error_path,
    )

    plot_center_median_and_p90(
        summary,
        center_distribution_path,
    )

    print(
        "\n"
        + "=" * 140
    )
    print(
        "V4 MONTE CARLO SUMMARY"
    )
    print(
        "=" * 140
    )

    display_columns = [
        "outlier_percent",
        "method",
        "attempted_trials",
        "successful_trials",
        "success_rate",
        "physically_valid_trials",
        "physical_valid_rate",
        "conditional_valid_rate",
        "center_mae_mean_mhz",
        "center_mae_median_mhz",
        "center_mae_p90_mhz",
        "fwhm_mae_mean_mhz",
        "model_rmse_mean",
        "catastrophic_rate_given_success",
        "hampel_flagged_count_mean",
        "detected_candidate_count_mean",
    ]

    print(
        summary[
            display_columns
        ].to_string(
            index=False,
            float_format=(
                lambda value:
                f"{value:.7f}"
            ),
        )
    )

    failed_results = raw_results[
        ~raw_results["success"]
    ]

    print(
        "\n"
        + "=" * 140
    )
    print(
        "FAILURE INFORMATION"
    )
    print(
        "=" * 140
    )
    print(
        f"Failed pipeline records: "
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

    print(
        "\n"
        + "=" * 140
    )
    print(
        "SAVED FILES"
    )
    print(
        "=" * 140
    )
    print(raw_results_path)
    print(summary_path)
    print(success_rate_path)
    print(physical_valid_path)
    print(conditional_valid_path)
    print(center_error_path)
    print(center_distribution_path)

    plt.show()


if __name__ == "__main__":
    main()