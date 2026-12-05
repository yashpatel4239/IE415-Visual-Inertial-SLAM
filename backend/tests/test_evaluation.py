import math
from pathlib import Path
import numpy as np
import pytest

from backend.app.core.config import settings
from backend.app.services.evaluation_service import evaluation_service
from backend.app.models.schemas import EvaluationRequest, MarkerInnovationLog


def _require_dataset(dataset_id: str) -> None:
    if not (settings.EXTRACTED_DIR / dataset_id).exists() and not (
        settings.FALLBACK_DATA_DIR / "extracted" / dataset_id
    ).exists():
        pytest.skip(f"Real dataset '{dataset_id}' not present in F: or fallback storage.")


def test_umeyama_alignment_se3_rigid():
    """Verify SE(3) Umeyama alignment with known rotation and translation."""
    N = 50
    t = np.linspace(0, 2 * math.pi, N)
    P_gt = np.column_stack([np.cos(t), np.sin(t), 0.1 * t])

    theta = math.pi / 4.0
    R_true = np.array([
        [math.cos(theta), -math.sin(theta), 0.0],
        [math.sin(theta),  math.cos(theta), 0.0],
        [0.0,              0.0,             1.0],
    ])
    t_true = np.array([2.0, -1.0, 0.5])

    P_est = (R_true.T @ (P_gt - t_true).T).T

    res = evaluation_service.compute_umeyama_alignment(P_est, P_gt, with_scale=False)

    assert res["ate_rmse"] < 1e-4
    assert res["ate_mean"] < 1e-4
    assert res["ate_median"] < 1e-4
    np.testing.assert_allclose(res["R"], R_true, atol=1e-4)
    np.testing.assert_allclose(res["t"], t_true, atol=1e-4)
    assert abs(res["scale"] - 1.0) < 1e-4


def test_umeyama_alignment_sim3_scale():
    """Verify Sim(3) Umeyama alignment recovers arbitrary scale factor (e.g. for monocular VO)."""
    N = 40
    t = np.linspace(0, 5.0, N)
    P_gt = np.column_stack([t, 0.5 * t, 0.1 * t ** 2])

    scale_true = 2.75
    P_est = P_gt / scale_true

    res = evaluation_service.compute_umeyama_alignment(P_est, P_gt, with_scale=True)
    assert abs(res["scale"] - scale_true) < 1e-4
    assert res["ate_rmse"] < 1e-4


def test_path_metrics_closed_loop_handling():
    """Verify endpoint drift is reported as None when closed_loop=False, and as a float when closed_loop=True."""
    # 10m open-loop path along X axis
    pts = np.zeros((11, 3))
    pts[:, 0] = np.arange(11)

    # 1. Open-loop request (default): endpoint drift must be None
    m_open = evaluation_service.compute_path_metrics(pts, closed_loop=False)
    assert abs(m_open["path_length"] - 10.0) < 1e-3
    assert m_open["endpoint_drift"] is None
    assert m_open["endpoint_drift_pct"] is None
    assert m_open["drift_per_meter"] is None

    # 2. Closed-loop request: endpoint drift is computed
    m_closed = evaluation_service.compute_path_metrics(pts, closed_loop=True)
    assert abs(m_closed["path_length"] - 10.0) < 1e-3
    assert abs(m_closed["endpoint_drift"] - 10.0) < 1e-3
    assert abs(m_closed["endpoint_drift_pct"] - 100.0) < 1e-3
    assert abs(m_closed["drift_per_meter"] - 1.0) < 1e-3


def test_trajectory_smoothing():
    """Verify moving average smoothing reduces high-frequency noise."""
    N = 50
    t = np.linspace(0, 10, N)
    clean = np.column_stack([t, np.zeros(N), np.zeros(N)])
    noise = np.random.RandomState(42).normal(0, 0.05, size=(N, 3))
    noisy = clean + noise

    smoothed = evaluation_service.smooth_trajectory(noisy, window_size=5)
    assert smoothed.shape == noisy.shape

    raw_len = np.sum(np.linalg.norm(np.diff(noisy, axis=0), axis=1))
    smooth_len = np.sum(np.linalg.norm(np.diff(smoothed, axis=0), axis=1))

    # Smoothing eliminates noise path inflation
    assert smooth_len < raw_len


def test_loop_closure_from_innovations_no_fabrication():
    """Verify that loop closure metrics use true pre-update innovations with no fabricated orientation values."""
    # Case A: Continuous tracking with no gaps >= 2.0s -> loop events = 0, residuals = None
    innovations_continuous = [
        MarkerInnovationLog(
            timestamp_nanos=i * 33_333_333,
            marker_id=0,
            time_since_last_seen_sec=0.033,
            pre_update_pos_residual_m=0.015,
            pre_update_rot_residual_deg=0.85,
            is_loop_closure_candidate=False,
            position_jump_m=0.005,
        )
        for i in range(10)
    ]
    res_a = evaluation_service.compute_loop_closure_from_innovations(innovations_continuous)
    assert res_a["loop_closure_events_count"] == 0
    assert res_a["mean_loop_position_residual_meters"] is None
    assert res_a["mean_loop_orientation_residual_deg"] is None
    assert res_a["max_loop_position_residual_meters"] is None

    # Case B: Re-observation after 3.5s gap -> loop event detected with real values
    innovations_reobs = innovations_continuous + [
        MarkerInnovationLog(
            timestamp_nanos=10 * 1_000_000_000,
            marker_id=0,
            time_since_last_seen_sec=3.5,
            pre_update_pos_residual_m=0.042,
            pre_update_rot_residual_deg=1.85,
            is_loop_closure_candidate=True,
            position_jump_m=0.012,
        )
    ]
    res_b = evaluation_service.compute_loop_closure_from_innovations(innovations_reobs)
    assert res_b["loop_closure_events_count"] == 1
    assert abs(res_b["mean_loop_position_residual_meters"] - 0.042) < 1e-4
    assert abs(res_b["mean_loop_orientation_residual_deg"] - 1.85) < 1e-4
    assert abs(res_b["max_loop_position_residual_meters"] - 0.042) < 1e-4


def test_real_dataset_evaluation_service():
    """Verify evaluation service runs on real dataset dataset_20261102_215815 without error."""
    _require_dataset("dataset_20261102_215815")
    req = EvaluationRequest(
        dataset_id="dataset_20261102_215815",
        closed_loop=False,
        include_imu_dead_reckoning=True,
        include_es_ekf_no_markers=True,
        include_es_ekf_with_markers=False,
    )
    result = evaluation_service.evaluate_dataset(req)
    assert result.status == "SUCCESS"
    assert result.camera_frames_total == 1101
    assert result.marker_detection_rate_pct > 0.0
    assert len(result.methods_evaluated) == 2
    for m in result.methods_evaluated:
        assert m.path_length_meters >= 0.0
        assert m.duration_seconds > 0.0
        assert m.endpoint_drift_meters is None
        assert not m.ground_truth_available
        assert "endpoint_drift_meters" in m.metrics_skipped_reasons


def test_ground_truth_parsing_and_types():
    """Verify parsing of landmark CSV, waypoint CSV, and trajectory CSV."""
    from backend.app.core.config import settings

    # 1. Landmark CSV
    lm_csv = Path("backend/app/resources/ground_truth/sample_landmarks_gt.csv")
    gt_lm = evaluation_service.parse_ground_truth(lm_csv)
    assert gt_lm is not None
    assert gt_lm.gt_type == "landmarks"
    assert len(gt_lm.landmarks) == 6
    assert 0 in gt_lm.landmarks
    np.testing.assert_allclose(gt_lm.landmarks[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(gt_lm.landmarks[1], [1.520, 0.0, 0.0])
    assert "Marker 0" in gt_lm.alignment_stated

    # 2. Waypoint CSV
    wp_csv = Path("backend/app/resources/ground_truth/sample_waypoints_gt.csv")
    gt_wp = evaluation_service.parse_ground_truth(wp_csv)
    assert gt_wp is not None
    assert gt_wp.gt_type == "waypoints"
    assert len(gt_wp.waypoints) == 5
    assert gt_wp.waypoints[0]["id"] == "wp_start"
    np.testing.assert_allclose(gt_wp.waypoints[0]["pos"], [0.0, 0.0, 0.0])
    assert gt_wp.waypoints[0]["t_sec"] == 1.500

    # 3. Trajectory CSV
    traj_csv = Path("backend/app/resources/ground_truth/sample_trajectory_gt.csv")
    gt_traj = evaluation_service.parse_ground_truth(traj_csv)
    assert gt_traj is not None
    assert gt_traj.gt_type == "trajectory"
    assert len(gt_traj.trajectory_points) == 17
    assert len(gt_traj.trajectory_timestamps) == 17


def test_trajectory_evaluation_interpolated_unequal_lengths():
    """Verify ATE RMSE evaluation with unequal sample counts (e.g. 100 estimated vs 17 GT points) via interpolation."""
    # 100 estimated points over 16.0s
    N_est = 100
    t_est = np.linspace(0.0, 16.0, N_est)
    P_est = np.column_stack([np.sin(t_est * 0.2), np.cos(t_est * 0.2), 0.05 * t_est])

    # 17 ground truth points at different sample times
    N_gt = 17
    t_gt = np.linspace(0.0, 16.0, N_gt)
    P_gt = np.column_stack([np.sin(t_gt * 0.2), np.cos(t_gt * 0.2), 0.05 * t_gt])

    traj_csv = Path("backend/app/resources/ground_truth/sample_trajectory_gt.csv")
    gt = evaluation_service.parse_ground_truth(traj_csv)

    # Evaluate directly with unequal lengths (100 != 17)
    res = evaluation_service.evaluate_ground_truth_for_method(
        method_name="TEST_METHOD",
        pts=P_est,
        ts=t_est,
        gt=gt,
        mapping_res=None,
    )

    assert res["ate_rmse_se3"] is not None
    assert res["ate_rmse_se3"] >= 0.0
    assert res["rpe_trans"] is not None


def test_waypoint_ground_truth_evaluation():
    """Verify discrete waypoint evaluation at stationary stop timestamps."""
    t_est = np.linspace(0.0, 20.0, 200)
    # Estimate passes near waypoints
    P_est = np.column_stack([t_est * 0.1, np.zeros(200), np.zeros(200)])

    wp_csv = Path("backend/app/resources/ground_truth/sample_waypoints_gt.csv")
    gt_wp = evaluation_service.parse_ground_truth(wp_csv)

    res = evaluation_service.evaluate_ground_truth_for_method(
        method_name="TEST_METHOD",
        pts=P_est,
        ts=t_est,
        gt=gt_wp,
        mapping_res=None,
    )

    assert res["waypoint_rmse"] is not None
    assert res["waypoint_errors"] is not None
    assert len(res["waypoint_errors"]) == 5
    assert "wp_start" in res["waypoint_errors"]


def test_detect_stationary_intervals_synthetic():
    """Verify automatic stop detection detects intervals >= 1.5s and rejects motion intervals."""
    # 400 Hz IMU simulation over 15 seconds
    dt = 0.0025
    t = np.arange(0.0, 15.0, dt)
    N = len(t)

    # Base gravity on Z
    acc = np.zeros((N, 3))
    acc[:, 2] = 9.81
    gyr = np.zeros((N, 3))

    # Add sensor noise
    rng = np.random.RandomState(42)
    acc += rng.normal(0, 0.02, size=acc.shape)
    gyr += rng.normal(0, 0.005, size=gyr.shape)

    # Add dynamic motion from 3.0s to 6.0s (walking: oscillating accel and gyro)
    walk_mask_1 = (t >= 3.0) & (t <= 6.0)
    acc[walk_mask_1, 0] += 2.0 * np.sin(2 * np.pi * 2.0 * t[walk_mask_1])
    acc[walk_mask_1, 2] += 1.5 * np.cos(2 * np.pi * 2.0 * t[walk_mask_1])
    gyr[walk_mask_1, 1] += 0.4 * np.sin(2 * np.pi * 2.0 * t[walk_mask_1])

    # Dynamic motion from 8.5s to 11.5s
    walk_mask_2 = (t >= 8.5) & (t <= 11.5)
    acc[walk_mask_2, 0] += 2.5 * np.sin(2 * np.pi * 2.0 * t[walk_mask_2])
    gyr[walk_mask_2, 2] += 0.5 * np.cos(2 * np.pi * 2.0 * t[walk_mask_2])

    stops = evaluation_service.detect_stationary_intervals_from_data(
        acc_t=t,
        acc_val=acc,
        gyr_t=t,
        gyr_val=gyr,
        min_duration_sec=1.5,
    )

    # Expected 3 stationary stops:
    # 1. 0.0s to 3.0s
    # 2. 6.0s to 8.5s
    # 3. 11.5s to 15.0s
    assert len(stops) == 3
    for s in stops:
        assert s.duration_sec >= 1.5
        assert s.accel_variance < 0.05
        assert s.gyro_variance < 0.015

    assert stops[0].t_start_sec < 0.5
    assert stops[0].t_end_sec > 2.5

    assert 5.5 < stops[1].t_start_sec < 6.5
    assert 8.0 < stops[1].t_end_sec < 9.0

    assert 11.0 < stops[2].t_start_sec < 12.0
    assert stops[2].t_end_sec > 14.5


def test_waypoint_matching_to_detected_stops():
    """Verify matching of waypoint CSV rows to detected stops in temporal order without t_sec."""
    # Synthetic waypoints with NO t_sec
    csv_content = """# Waypoint CSV without t_sec
wp_01,0.000,0.000,0.000
wp_02,1.500,0.000,0.000
wp_03,3.000,1.200,-0.050
"""
    gt_wp = evaluation_service.parse_ground_truth(csv_content, gt_type="waypoints")
    assert gt_wp is not None
    assert len(gt_wp.waypoints) == 3
    assert all(w["t_sec"] is None for w in gt_wp.waypoints)

    from backend.app.models.schemas import DetectedStopInfo
    fake_stops = [
        DetectedStopInfo(stop_index=0, t_start_sec=0.0, t_end_sec=2.5, t_center_sec=1.25, duration_sec=2.5, accel_variance=0.005, gyro_variance=0.0005),
        DetectedStopInfo(stop_index=1, t_start_sec=6.0, t_end_sec=8.5, t_center_sec=7.25, duration_sec=2.5, accel_variance=0.006, gyro_variance=0.0006),
        DetectedStopInfo(stop_index=2, t_start_sec=12.0, t_end_sec=14.5, t_center_sec=13.25, duration_sec=2.5, accel_variance=0.005, gyro_variance=0.0005),
    ]

    matches, warnings = evaluation_service.match_waypoints_to_stops(gt_wp.waypoints, fake_stops)

    assert len(warnings) == 0  # 3 stops == 3 waypoints
    assert len(matches) == 3

    assert matches[0].waypoint_id == "wp_01"
    assert matches[0].stop_index == 0
    assert matches[0].t_sec == 1.25
    assert matches[0].timing_source == "AUTO_DETECTED_STOP"
    assert matches[0].matched is True

    assert matches[1].waypoint_id == "wp_02"
    assert matches[1].stop_index == 1
    assert matches[1].t_sec == 7.25

    assert matches[2].waypoint_id == "wp_03"
    assert matches[2].stop_index == 2
    assert matches[2].t_sec == 13.25


def test_waypoint_matching_mismatch_warning():
    """Verify warning is issued when detected stop count differs from waypoint count."""
    csv_content = """# 4 waypoints without t_sec
wp_A,0.0,0.0,0.0
wp_B,1.0,0.0,0.0
wp_C,2.0,0.0,0.0
wp_D,3.0,0.0,0.0
"""
    gt_wp = evaluation_service.parse_ground_truth(csv_content, gt_type="waypoints")
    assert gt_wp is not None

    from backend.app.models.schemas import DetectedStopInfo
    # Only 2 stops detected
    fake_stops = [
        DetectedStopInfo(stop_index=0, t_start_sec=0.0, t_end_sec=2.0, t_center_sec=1.0, duration_sec=2.0, accel_variance=0.005, gyro_variance=0.0005),
        DetectedStopInfo(stop_index=1, t_start_sec=5.0, t_end_sec=7.0, t_center_sec=6.0, duration_sec=2.0, accel_variance=0.005, gyro_variance=0.0005),
    ]

    matches, warnings = evaluation_service.match_waypoints_to_stops(gt_wp.waypoints, fake_stops)

    # Must produce a stop count mismatch warning
    assert len(warnings) == 1
    assert "Stop count mismatch" in warnings[0]
    assert "detected 2" in warnings[0]
    assert "defines 4" in warnings[0]

    assert matches[0].matched is True
    assert matches[1].matched is True
    assert matches[2].matched is False
    assert matches[2].timing_source == "UNMATCHED"
    assert matches[3].matched is False


def test_real_dataset_stop_detection():
    """Verify stationary stop detection runs on real dataset dataset_20261102_215815."""
    _require_dataset("dataset_20261102_215815")
    stops = evaluation_service.detect_stationary_intervals("dataset_20261102_215815")
    assert len(stops) >= 2
    for s in stops:
        assert s.duration_sec >= 1.5
        assert s.t_start_sec >= 0.0
        assert s.t_end_sec > s.t_start_sec
        assert s.accel_variance < 0.05
        assert s.gyro_variance < 0.015
