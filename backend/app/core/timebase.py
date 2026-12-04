from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class SamplingStats:
    sample_count: int
    duration_seconds: float
    mean_rate_hz: float
    median_interval_ms: float
    min_interval_ms: float
    max_interval_ms: float
    jitter_std_ms: float
    dropped_or_delayed_count: int  # intervals > 2 * median
    is_strictly_monotonic: bool
    negative_step_count: int


@dataclass
class TimebaseAnalysis:
    camera_stats: SamplingStats
    accel_stats: SamplingStats
    gyro_stats: SamplingStats
    clock_domain_status: str  # "MATCHED_MONOTONIC", "EMPIRICAL_OFFSET_COMPUTED", "UNSYNCHRONIZED_ANOMALY"
    estimated_offset_ns: int
    offset_uncertainty_ns: float
    drift_rate_ppm: float  # parts per million (slope difference from 1.0)
    warnings: list[str]


def compute_sampling_stats(timestamps_ns: np.ndarray, expected_interval_ms: Optional[float] = None) -> SamplingStats:
    """Computes rigorous sampling frequency, jitter, and monotonicity statistics."""
    n = len(timestamps_ns)
    if n < 2:
        return SamplingStats(
            sample_count=n,
            duration_seconds=0.0,
            mean_rate_hz=0.0,
            median_interval_ms=0.0,
            min_interval_ms=0.0,
            max_interval_ms=0.0,
            jitter_std_ms=0.0,
            dropped_or_delayed_count=0,
            is_strictly_monotonic=True,
            negative_step_count=0,
        )

    deltas_ns = np.diff(timestamps_ns)
    negative_steps = int(np.sum(deltas_ns <= 0))
    is_strictly_monotonic = bool(negative_steps == 0)

    # Convert to milliseconds for interpretable jitter metrics
    deltas_ms = deltas_ns / 1_000_000.0
    duration_s = float((timestamps_ns[-1] - timestamps_ns[0]) / 1_000_000_000.0)

    # Sampling rate is number of intervals (n - 1) over total duration
    mean_rate = float((n - 1) / duration_s) if duration_s > 0 else 0.0
    median_ms = float(np.median(deltas_ms))
    min_ms = float(np.min(deltas_ms))
    max_ms = float(np.max(deltas_ms))
    jitter_std = float(np.std(deltas_ms))

    # Delayed or dropped samples: intervals larger than 2x median or expected
    ref_interval = expected_interval_ms if expected_interval_ms is not None else median_ms
    delayed_count = int(np.sum(deltas_ms > 2.0 * ref_interval)) if ref_interval > 0 else 0

    return SamplingStats(
        sample_count=n,
        duration_seconds=duration_s,
        mean_rate_hz=round(mean_rate, 2),
        median_interval_ms=round(median_ms, 3),
        min_interval_ms=round(min_ms, 3),
        max_interval_ms=round(max_ms, 3),
        jitter_std_ms=round(jitter_std, 4),
        dropped_or_delayed_count=delayed_count,
        is_strictly_monotonic=is_strictly_monotonic,
        negative_step_count=negative_steps,
    )


def analyze_clock_synchronization(
    cam_timestamps_ns: np.ndarray,
    imu_timestamps_ns: np.ndarray,
    cam_sys_ref_ns: Optional[np.ndarray] = None,
    imu_sys_ref_ns: Optional[np.ndarray] = None,
) -> tuple[int, float, float, str, list[str]]:
    """Analyzes clock domains between camera and IMU using empirical measurements.
    
    Returns:
        (estimated_offset_ns, uncertainty_ns, drift_rate_ppm, status, warnings)
    """
    warnings: list[str] = []

    if len(cam_timestamps_ns) == 0 or len(imu_timestamps_ns) == 0:
        return 0, 0.0, 0.0, "INSUFFICIENT_DATA", ["Missing sensor or camera timestamps."]

    t_cam_start = int(cam_timestamps_ns[0])
    t_imu_start = int(imu_timestamps_ns[0])
    raw_start_diff = t_cam_start - t_imu_start

    # If explicit concurrent system clock reference samples are available (from TimebaseSampler)
    if cam_sys_ref_ns is not None and imu_sys_ref_ns is not None and len(cam_sys_ref_ns) > 5:
        # Fit linear relation: t_sensor = alpha * t_sys + beta
        cam_fit = np.polyfit(cam_sys_ref_ns, cam_timestamps_ns, 1)
        imu_fit = np.polyfit(imu_sys_ref_ns, imu_timestamps_ns, 1)
        drift_ppm = float(abs(cam_fit[0] - imu_fit[0]) * 1e6)
        estimated_offset = int(cam_fit[1] - imu_fit[1])
        uncertainty = float(np.std(cam_timestamps_ns - (cam_fit[0] * cam_sys_ref_ns + cam_fit[1])))
        status = "EMPIRICAL_FIT_VERIFIED"
    else:
        # Evaluate overlap window
        overlap_start = max(t_cam_start, t_imu_start)
        overlap_end = min(cam_timestamps_ns[-1], imu_timestamps_ns[-1])
        
        # Check if domains are in completely different epochs (> 100 seconds apart)
        if abs(raw_start_diff) > 100_000_000_000:
            status = "EPOCH_MISMATCH_DETECTED"
            estimated_offset = raw_start_diff
            uncertainty = 10_000_000.0  # 10 ms nominal
            drift_ppm = 0.0
            warnings.append(
                f"Camera and IMU timestamps have large epoch difference: {raw_start_diff / 1e9:.2f} s. "
                "Explicit empirical offset correction required."
            )
        else:
            status = "MATCHED_MONOTONIC"
            estimated_offset = raw_start_diff
            uncertainty = 1_000_000.0  # 1 ms nominal
            drift_ppm = 0.0
            if overlap_end <= overlap_start:
                warnings.append("Camera and IMU streams do not overlap in time.")

    return estimated_offset, uncertainty, drift_ppm, status, warnings
