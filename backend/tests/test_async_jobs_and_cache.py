import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import HTTPException

from backend.app.models.schemas import ExtrinsicCalibrationRequest, MappingRequest
from backend.app.services.mapping_service import RoomMappingService, _room_map_cache
from backend.app.services.extrinsic_calibration_service import (
    ExtrinsicCalibrationService,
    _extrinsic_result_cache,
)
from backend.app.services.task_manager import DatasetTaskManager, dataset_task_manager
from backend.app.api.v1.endpoints.mapping import (
    _map_cache,
    build_room_map as ep_build_room_map,
    get_room_map as ep_get_room_map,
    start_build_room_map as ep_start_build_room_map,
)
from backend.app.api.v1.endpoints.fusion import (
    _fusion_cache,
    get_es_ekf_result as ep_get_es_ekf_result,
    start_run_es_ekf as ep_start_run_es_ekf,
)
from backend.app.api.v1.endpoints.evaluation import (
    _eval_cache,
    get_benchmark as ep_get_benchmark,
    start_benchmark as ep_start_benchmark,
)


def test_task_manager_per_dataset_lock():
    mgr = DatasetTaskManager()
    ok1, err1 = mgr.try_acquire_dataset("ds_A", "MAPPING")
    assert ok1 is True and err1 is None

    # Same dataset blocked regardless of job type
    ok2, err2 = mgr.try_acquire_dataset("ds_A", "FUSION")
    assert ok2 is False
    assert "busy" in err2.lower()
    assert "ds_A" in err2

    # Different dataset allowed in parallel
    ok_other, err_other = mgr.try_acquire_dataset("ds_B", "MAPPING")
    assert ok_other is True and err_other is None

    mgr.release_dataset("ds_A")
    mgr.release_dataset("ds_B")

    ok3, _ = mgr.try_acquire_dataset("ds_A", "FUSION")
    assert ok3 is True
    mgr.release_dataset("ds_A")


def test_get_endpoints_do_not_auto_compute_and_return_404():
    ds_id = "nonexistent_ds_for_404_check_999"
    _map_cache.pop(ds_id, None)
    _fusion_cache.pop(ds_id, None)
    _eval_cache.pop(ds_id, None)

    with patch("backend.app.services.mapping_service.room_mapping_service.build_room_map") as mock_map, \
         patch("backend.app.services.es_ekf_service.es_ekf_service.run_filter") as mock_ekf, \
         patch("backend.app.services.evaluation_service.evaluation_service.evaluate_dataset") as mock_eval:
        with pytest.raises(HTTPException) as exc_map:
            ep_get_room_map(ds_id)
        with pytest.raises(HTTPException) as exc_ekf:
            ep_get_es_ekf_result(ds_id)
        with pytest.raises(HTTPException) as exc_ev:
            ep_get_benchmark(ds_id)

        assert exc_map.value.status_code == 404
        assert exc_ekf.value.status_code == 404
        assert exc_ev.value.status_code == 404
        assert "No result yet" in exc_ev.value.detail

        mock_map.assert_not_called()
        mock_ekf.assert_not_called()
        mock_eval.assert_not_called()


def test_api_409_conflict_when_dataset_busy():
    ds_id = "busy_test_ds_123"
    ok, _ = dataset_task_manager.try_acquire_dataset(ds_id, "MAPPING")
    assert ok is True
    try:
        for fn in (ep_build_room_map, ep_start_build_room_map, ep_start_run_es_ekf, ep_start_benchmark):
            with pytest.raises(HTTPException) as exc:
                fn(ds_id)
            assert exc.value.status_code == 409
            assert "busy" in exc.value.detail.lower()
    finally:
        dataset_task_manager.release_dataset(ds_id)


def test_aruco_disk_cache_shared_between_mapping_and_extrinsics(tmp_path: Path):
    ds_id = "synth_cache_ds"
    ds_dir = tmp_path / ds_id
    ds_dir.mkdir(parents=True)

    # Create dummy images.csv + imu_gyro.csv (sufficient samples) + aruco_cache JSON
    with open(ds_dir / "images.csv", "w", encoding="utf-8") as f:
        f.write("frame_index,timestamp_nanos,file_name\n")
        for i in range(6):
            f.write(f"{i},{1_000_000_000 + i * 33_333_333},frames/frame_{i:04d}.jpg\n")

    with open(ds_dir / "imu_gyro.csv", "w", encoding="utf-8") as f:
        f.write("timestamp_nanos,wx,wy,wz\n")
        for i in range(250):
            f.write(f"{1_000_000_000 + i * 2_500_000},0.0,0.0,0.0\n")

    svc = RoomMappingService(data_dir=tmp_path)
    ext_svc = ExtrinsicCalibrationService(data_dir=tmp_path)
    K, D, calib_id = svc._get_active_camera_params(ds_id)
    ext_K, ext_D, ext_calib_id = ext_svc._get_active_camera_params()
    assert calib_id == ext_calib_id

    cache_path = svc._detection_cache_path(ds_dir, calib_id, 0.100)
    R_eye_flat = [round(float(x), 7) for x in np.eye(3).flatten()]
    t_sample = [0.0, 0.0, 1.0]
    c2d = [[100.0, 100.0], [200.0, 100.0], [200.0, 200.0], [100.0, 200.0]]
    frames_payload = {
        str(i): [[0, c2d, [[R_eye_flat, t_sample, 0.45]]]] for i in range(6)
    }
    cache_path.write_text(
        json.dumps(
            {
                "calib_id": calib_id,
                "marker_size_m": 0.100,
                "total_frames": 6,
                "frames": frames_payload,
            }
        ),
        encoding="utf-8",
    )

    _room_map_cache.clear()
    _extrinsic_result_cache.clear()

    with patch("cv2.imread", side_effect=AssertionError("Should NOT read JPEGs when aruco_cache exists!")):
        progress_events = []
        map_res = svc.build_room_map(
            MappingRequest(dataset_id=ds_id, marker_size_m=0.100, min_observations_for_landmark=3),
            progress_callback=lambda pct, st, msg: progress_events.append((pct, st, msg)),
        )
        assert map_res.status == "SUCCESS"
        assert map_res.landmarks_count >= 1
        assert progress_events[-1][0] == 100

        ext_res = ext_svc.calibrate_rotational_extrinsics(
            ExtrinsicCalibrationRequest(dataset_id=ds_id, marker_size_m=0.100)
        )
        # Should finish cleanly via aruco_cache without calling cv2.imread
        assert ext_res.status in ("CONDITIONING_INSUFFICIENT", "INSUFFICIENT_VIEWS")


def test_background_job_runner_and_status_lifecycle():
    import time

    mgr = DatasetTaskManager()
    events = []

    def _job(cb):
        cb(25, "STEP1", "Quarter way")
        time.sleep(0.05)
        cb(75, "STEP2", "Three quarters")
        return {"ok": True, "val": 42}

    started = mgr.start_background_job("ds_bg_1", "MAPPING", _job, on_success=lambda r: events.append(r))
    assert started["status"] == "RUNNING"

    deadline = time.time() + 3.0
    st = mgr.get_job_status("ds_bg_1", "MAPPING")
    while st["status"] == "RUNNING" and time.time() < deadline:
        time.sleep(0.02)
        st = mgr.get_job_status("ds_bg_1", "MAPPING")

    assert st["status"] == "COMPLETED"
    assert st["progress_pct"] == 100
    assert st["result"] == {"ok": True, "val": 42}
    assert events == [{"ok": True, "val": 42}]

    # Lock must be released after completion
    ok_next, _ = mgr.try_acquire_dataset("ds_bg_1", "FUSION")
    assert ok_next is True
    mgr.release_dataset("ds_bg_1")


def test_evaluation_request_payload_normalization_and_no_gt_defaults():
    from pydantic import ValidationError
    from backend.app.models.schemas import EvaluationRequest

    # Minimal body (as if caller omits dataset_id and all GT fields)
    r1 = EvaluationRequest(closed_loop=True)
    assert r1.dataset_id is None
    assert r1.closed_loop is True
    assert r1.ground_truth_type is None
    assert r1.ground_truth_content is None

    # Empty strings / "none" / "auto" normalize cleanly to None
    r2 = EvaluationRequest(
        dataset_id="ds_1",
        closed_loop=True,
        ground_truth_type="",
        ground_truth_content="   ",
        ground_truth_csv_path="",
    )
    assert r2.ground_truth_type is None
    assert r2.ground_truth_content is None
    assert r2.ground_truth_csv_path is None

    # Case-insensitive GT type normalization
    r3 = EvaluationRequest(ground_truth_type="WAYPOINTS", ground_truth_content="wp_id,x,y,z\nWP1,0,0,0")
    assert r3.ground_truth_type == "waypoints"

    # Invalid GT type still fails validation with clear schema error
    with pytest.raises(ValidationError):
        EvaluationRequest(ground_truth_type="invalid_gt_mode")


def test_compute_path_metrics_raw_vs_smoothed_and_closed_loop():
    from backend.app.services.evaluation_service import EvaluationService

    # Straight walk 0->2m and return back to (0.1, 0, 0) with zigzag jitter
    pts = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.2, 0.0],
        [1.0, -0.2, 0.0],
        [1.5, 0.2, 0.0],
        [2.0, 0.0, 0.0],
        [1.5, -0.2, 0.0],
        [1.0, 0.2, 0.0],
        [0.5, -0.2, 0.0],
        [0.1, 0.0, 0.0],
    ], dtype=np.float64)

    pm_closed = EvaluationService.compute_path_metrics(pts, closed_loop=True, window_size=5)
    assert pm_closed["raw_path_length"] > pm_closed["path_length"]
    assert pm_closed["endpoint_drift"] == pytest.approx(0.1, abs=1e-4)
    assert pm_closed["endpoint_drift_pct"] is not None
    assert pm_closed["drift_per_meter"] is not None

    pm_open = EvaluationService.compute_path_metrics(pts, closed_loop=False, window_size=5)
    assert pm_open["endpoint_drift"] is None
    assert pm_open["endpoint_drift_pct"] is None
    assert pm_open["drift_per_meter"] is None


def test_marker_reference_metrics_holdout_and_horizons_and_csv_export(tmp_path: Path):
    from backend.app.models.schemas import (
        DatasetEvaluationResult,
        RoomMapResult,
        RoomTrajectoryPoint,
        TrajectoryEvaluationMetrics,
    )
    from backend.app.services.evaluation_service import EvaluationService

    ds_id = "synth_eval_export"
    (tmp_path / ds_id).mkdir(parents=True)

    # Synthetic reference map trajectory from t=0 to t=12s (13 frames)
    sim_t0_ns = 1_000_000_000
    ref_traj = [
        RoomTrajectoryPoint(
            frame_index=i,
            timestamp_nanos=sim_t0_ns + i * 1_000_000_000,
            position_world=[0.1 * i, 0.0, 0.0],
            orientation_quat_wxyz=[1.0, 0.0, 0.0, 0.0],
            orientation_euler_deg=[0.0, 0.0, 0.0],
            observed_marker_ids=[0],
            reprojection_rmse_px=0.5,
            status="TRACKED",
        )
        for i in range(13)
    ]
    map_res = RoomMapResult(
        dataset_id=ds_id,
        status="SUCCESS",
        world_frame_definition="PRIMARY_ARUCO_ORIGIN",
        primary_anchor_marker_id=0,
        total_frames_processed=13,
        frames_with_detections=13,
        landmarks_count=1,
        landmarks=[],
        trajectory_points_count=13,
        trajectory=ref_traj,
        mean_trajectory_reprojection_rmse=0.5,
        multi_marker_bundle_count=0,
        diagnostics=[],
        warnings=[],
    )

    ts = np.arange(0.0, 12.5, 1.0)
    # Introduce 0.02 m error on stride=4 fused frames, 0.10 m error on held-out 3/4 frames
    pts = np.array([
        [0.1 * i + (0.02 if i % 4 == 0 else 0.10), 0.0, 0.0] for i in range(len(ts))
    ])
    quats = [[1.0, 0.0, 0.0, 0.0] for _ in range(len(ts))]

    ref_hold = EvaluationService.compute_marker_reference_metrics(
        mapping_res=map_res,
        sim_t0_ns=sim_t0_ns,
        ts=ts,
        pts=pts,
        quats_wxyz=quats,
        R_cb=np.eye(3),
        t_cb=np.zeros(3),
        align_mode="DIRECT",
        holdout_stride=4,
    )
    # 13 total frames -> indices 0,4,8,12 fused (4 frames), 9 frames held-out
    assert ref_hold["samples_count"] == 9
    assert ref_hold["rmse"] == pytest.approx(0.1, abs=1e-4)
    assert ref_hold["mode"] == "HOLDOUT_STRIDE_4"
    assert ref_hold["err_5s"] == pytest.approx(0.1, abs=1e-4)
    assert ref_hold["err_10s"] == pytest.approx(0.1, abs=1e-4)
    assert ref_hold["err_20s"] is None  # sequence ends at 12s -> null, not fabricated!

    # Test CSV & JSON saving
    svc = EvaluationService()
    with patch.object(svc, "_get_dataset_dir", return_value=tmp_path / ds_id):
        res_obj = DatasetEvaluationResult(
            dataset_id=ds_id,
            status="SUCCESS",
            closed_loop_evaluated=True,
            camera_frames_total=13,
            frames_with_markers=13,
            marker_detection_rate_pct=100.0,
            methods_evaluated=[
                TrajectoryEvaluationMetrics(
                    method_name="ES_EKF_WITH_MARKERS_HOLDOUT",
                    total_states=13,
                    duration_seconds=12.0,
                    path_length_meters=1.2,
                    smoothed_path_length_meters=1.2,
                    raw_path_length_meters=1.25,
                    endpoint_drift_meters=0.05,
                    endpoint_drift_pct=4.2,
                    drift_per_meter=0.0417,
                    early_drift_5s_meters=ref_hold["err_5s"],
                    early_drift_10s_meters=ref_hold["err_10s"],
                    early_drift_20s_meters=ref_hold["err_20s"],
                    marker_ref_samples_count=ref_hold["samples_count"],
                    marker_ref_rmse_meters=ref_hold["rmse"],
                    marker_ref_mean_meters=ref_hold["mean"],
                    marker_ref_max_meters=ref_hold["max"],
                    marker_ref_evaluation_mode=ref_hold["mode"],
                    runtime_seconds=0.1,
                    realtime_factor=120.0,
                    closed_loop_evaluated=True,
                )
            ],
            trajectories_overlay={},
            notes=[],
        )
        json_p = svc.save_evaluation_result(ds_id, res_obj)
        csv_p = (tmp_path / ds_id) / "evaluation_metrics.csv"
        assert json_p.is_file()
        assert csv_p.is_file()
        csv_txt = csv_p.read_text(encoding="utf-8")
        assert "ES_EKF_WITH_MARKERS_HOLDOUT" in csv_txt
        assert "HOLDOUT_STRIDE_4" in csv_txt
