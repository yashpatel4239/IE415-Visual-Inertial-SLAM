import numpy as np
import pytest

from backend.app.core.timebase import (
    compute_sampling_stats,
    analyze_clock_synchronization,
)


def test_sampling_stats_perfect_30hz():
    # 30 Hz = 33,333,333 ns step
    step_ns = 33_333_333
    timestamps = np.array([i * step_ns for i in range(30)], dtype=np.int64)

    stats = compute_sampling_stats(timestamps, expected_interval_ms=1000.0 / 30.0)

    assert stats.sample_count == 30
    assert stats.is_strictly_monotonic is True
    assert stats.negative_step_count == 0
    assert abs(stats.mean_rate_hz - 30.0) < 0.2
    assert abs(stats.median_interval_ms - 33.333) < 0.01
    assert stats.jitter_std_ms < 0.001
    assert stats.dropped_or_delayed_count == 0


def test_sampling_stats_with_jitter_and_delays():
    # 200 Hz with simulated Gaussian jitter
    np.random.seed(42)
    step_ns = 5_000_000  # 5ms
    jitter_ns = np.random.normal(0, 500_000, 100).astype(np.int64)  # 0.5ms std dev
    timestamps = np.cumsum(np.maximum(1_000_000, step_ns + jitter_ns))
    
    # Introduce one delayed sample (15ms gap = 3x expected) without breaking monotonicity
    timestamps[50:] += 10_000_000

    stats = compute_sampling_stats(timestamps, expected_interval_ms=5.0)

    assert stats.sample_count == 100
    assert stats.is_strictly_monotonic is True
    assert stats.jitter_std_ms > 0.0
    assert stats.dropped_or_delayed_count >= 1


def test_sampling_stats_negative_steps():
    # Non-monotonic array
    timestamps = np.array([1000, 2000, 1500, 3000], dtype=np.int64)
    stats = compute_sampling_stats(timestamps)

    assert stats.is_strictly_monotonic is False
    assert stats.negative_step_count == 1


def test_clock_synchronization_matched():
    # Camera at 30Hz, IMU at 200Hz, same base epoch
    base_ns = 1_000_000_000
    cam_ts = np.array([base_ns + i * 33_333_333 for i in range(10)], dtype=np.int64)
    imu_ts = np.array([base_ns + j * 5_000_000 for j in range(60)], dtype=np.int64)

    offset_ns, uncertainty_ns, drift_ppm, status, warnings = analyze_clock_synchronization(
        cam_ts, imu_ts
    )

    assert status == "MATCHED_MONOTONIC"
    assert offset_ns == 0
    assert len(warnings) == 0


def test_clock_synchronization_epoch_mismatch():
    # Camera epoch is 1000 seconds ahead of IMU
    cam_ts = np.array([1000_000_000_000 + i * 33_333_333 for i in range(10)], dtype=np.int64)
    imu_ts = np.array([j * 5_000_000 for j in range(60)], dtype=np.int64)

    offset_ns, uncertainty_ns, drift_ppm, status, warnings = analyze_clock_synchronization(
        cam_ts, imu_ts
    )

    assert status == "EPOCH_MISMATCH_DETECTED"
    assert offset_ns > 0
    assert any("epoch difference" in w.lower() for w in warnings)
