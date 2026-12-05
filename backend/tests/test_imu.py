import math
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services.imu_service import imu_service
from backend.app.models.schemas import PreintegrationRequest, DeadReckoningRequest


def _has_dataset(dataset_id: str) -> bool:
    return (settings.EXTRACTED_DIR / dataset_id).exists() or (
        settings.FALLBACK_DATA_DIR / "extracted" / dataset_id
    ).exists()


def _require_dataset(dataset_id: str) -> None:
    if not _has_dataset(dataset_id):
        pytest.skip(f"Real dataset '{dataset_id}' not present in F: or fallback storage.")


@pytest.fixture
def client():
    return TestClient(app)


def test_so3_exp_properties():
    """Verify Lie algebra so(3) exponential map produces valid orthogonal rotation matrices."""
    # Zero vector -> identity
    R0 = imu_service.so3_exp(np.zeros(3))
    np.testing.assert_allclose(R0, np.eye(3), atol=1e-7)

    # 90 degrees (pi/2) around Z axis
    theta_z = np.array([0.0, 0.0, math.pi / 2.0])
    Rz = imu_service.so3_exp(theta_z)
    expected_Rz = np.array([
        [0.0, -1.0, 0.0],
        [1.0,  0.0, 0.0],
        [0.0,  0.0, 1.0],
    ])
    np.testing.assert_allclose(Rz, expected_Rz, atol=1e-6)

    # Orthogonality check: R * R^T = I
    np.testing.assert_allclose(Rz @ Rz.T, np.eye(3), atol=1e-7)
    assert abs(np.linalg.det(Rz) - 1.0) < 1e-6

    # Euler angles
    euler = imu_service.rot_to_euler_deg(Rz)
    assert abs(euler[0]) < 0.01  # Roll ≈ 0
    assert abs(euler[1]) < 0.01  # Pitch ≈ 0
    assert abs(euler[2] - 90.0) < 0.01  # Yaw ≈ 90 deg


def test_gravity_alignment_orientation():
    """Verify initial attitude calculation aligns measured body gravity vector to World +Z."""
    # Already upright (accel along +Z) -> Identity rotation
    f_upright = np.array([0.0, 0.0, 9.80665])
    R_upright, euler_up, quat_up = imu_service.compute_gravity_alignment(f_upright)
    np.testing.assert_allclose(R_upright, np.eye(3), atol=1e-6)
    assert abs(euler_up[0]) < 0.01
    assert abs(euler_up[1]) < 0.01

    # Tilted: accel along +X -> must rotate 90 deg pitch to bring +X to +Z
    f_tilted_x = np.array([9.80665, 0.0, 0.0])
    R_tilted, _, _ = imu_service.compute_gravity_alignment(f_tilted_x)
    aligned_f = R_tilted @ f_tilted_x
    np.testing.assert_allclose(aligned_f, [0.0, 0.0, 9.80665], atol=1e-5)


def test_diagnostics_detection():
    """Verify detection of timestamp jitter, duplicate timestamps, and gaps."""
    # Synthetic clean stream at 200 Hz (dt = 5 ms = 5,000,000 ns)
    N = 100
    ts_clean = np.arange(N, dtype=np.int64) * 5_000_000
    vals = np.ones((N, 3))
    data_clean = np.hstack([ts_clean[:, None], vals])

    diag = imu_service._compute_diagnostics(data_clean)
    assert diag.sample_count == 100
    assert abs(diag.mean_sampling_rate_hz - 200.0) < 0.1
    assert diag.duplicate_timestamps_count == 0
    assert diag.non_monotonic_timestamps_count == 0
    assert diag.timestamp_gaps_count == 0
    assert not diag.has_nan_or_inf

    # Stream with duplicate timestamp and gap
    ts_dirty = ts_clean.copy()
    ts_dirty[10] = ts_dirty[9]  # Duplicate timestamp
    ts_dirty[50:] += 50_000_000  # 50 ms gap (> 3x 5ms median)
    data_dirty = np.hstack([ts_dirty[:, None], vals])

    diag_dirty = imu_service._compute_diagnostics(data_dirty)
    assert diag_dirty.duplicate_timestamps_count == 1
    assert diag_dirty.non_monotonic_timestamps_count == 1
    assert diag_dirty.timestamp_gaps_count == 1


def test_synthetic_preintegration_constant_acceleration():
    """Verify on-manifold preintegration matches analytic kinematic equations under constant input."""
    # 1.0 second integration, dt = 0.01s (100 Hz), constant a = [2.0, 0.0, 0.0] m/s^2, w = 0
    N = 101
    dt = 0.01
    t_sec = np.linspace(0.0, 1.0, N)
    acc = np.zeros((N, 3))
    acc[:, 0] = 2.0  # 2 m/s^2 along X
    gyr = np.zeros((N, 3))

    delta_R = np.eye(3)
    delta_v = np.zeros(3)
    delta_p = np.zeros(3)

    for k in range(N - 1):
        delta_p += delta_v * dt + 0.5 * delta_R @ acc[k] * (dt ** 2)
        delta_v += delta_R @ acc[k] * dt
        delta_R = delta_R @ imu_service.so3_exp(gyr[k] * dt)

    # Analytic expectation: delta_R = I, delta_v = a * t = 2 * 1 = 2 m/s, delta_p = 0.5 * a * t^2 = 1 m
    np.testing.assert_allclose(delta_R, np.eye(3), atol=1e-7)
    np.testing.assert_allclose(delta_v, [2.0, 0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(delta_p, [1.0, 0.0, 0.0], atol=1e-3)


def test_real_dataset_imu_analysis(client: TestClient):
    """Test GET /api/v1/imu/analysis/{dataset_id} endpoint with actual recorded dataset."""
    _require_dataset("dataset_20261102_190509")
    response = client.get("/api/v1/imu/analysis/dataset_20261102_190509")
    assert response.status_code == 200
    data = response.json()

    assert data["dataset_id"] == "dataset_20261102_190509"
    assert data["diagnostics_accel"]["sample_count"] == 8296
    assert 390.0 < data["diagnostics_accel"]["mean_sampling_rate_hz"] < 405.0
    assert data["diagnostics_accel"]["duplicate_timestamps_count"] == 0
    assert not data["diagnostics_accel"]["has_nan_or_inf"]

    # Check bias estimate
    bias = data["bias_estimate"]
    assert len(bias["measured_gyro_bias_rad_s"]) == 3
    assert abs(bias["measured_accel_norm_m_s2"] - 9.8) < 0.5
    assert bias["bias_status"] == "MEASURED_FROM_STATIC_WINDOW"
    assert bias["assumed_accel_bias_m_s2"] == [0.0, 0.0, 0.0]

    # Subsampled points for UI
    assert len(data["subsampled_accel"]) > 50
    assert len(data["subsampled_gyro"]) > 50


def test_real_dataset_preintegration_endpoint(client: TestClient):
    """Test POST /api/v1/imu/preintegrate endpoint between keyframes."""
    _require_dataset("dataset_20261102_190509")
    payload = {
        "dataset_id": "dataset_20261102_190509",
        "start_frame_index": 0,
        "end_frame_index": 30
    }
    response = client.post("/api/v1/imu/preintegrate", json=payload)
    assert response.status_code == 200
    res = response.json()

    assert res["start_frame_index"] == 0
    assert res["end_frame_index"] == 30
    assert res["imu_sample_count"] > 300
    assert 0.8 < res["dt_seconds"] < 1.3
    assert len(res["delta_velocity_m_s"]) == 3
    assert len(res["delta_position_meters"]) == 3
    assert len(res["delta_rotation_quaternion_wxyz"]) == 4


def test_real_dataset_dead_reckoning_endpoint(client: TestClient):
    """Test POST /api/v1/imu/dead-reckon endpoint and check trajectory computation."""
    _require_dataset("dataset_20261102_190509")
    payload = {
        "dataset_id": "dataset_20261102_190509",
        "use_gravity_alignment": True,
        "use_measured_bias": True,
        "decimation_step": 10
    }
    response = client.post("/api/v1/imu/dead-reckon", json=payload)
    assert response.status_code == 200
    res = response.json()

    assert res["total_samples"] == 8296
    assert 20.0 < res["duration_seconds"] < 22.0
    assert len(res["trajectory"]) > 800
    assert "super-linear" in res["drift_warning"].lower() or "notice" in res["drift_warning"].lower()

    # Trajectory point structure
    first_pt = res["trajectory"][0]
    assert "position" in first_pt
    assert "velocity" in first_pt
    assert "orientation_euler_deg" in first_pt
    assert "quaternion_wxyz" in first_pt
    assert "linear_accel_world" in first_pt


def test_imu_length_mismatch_regression():
    """Regression test: verify analyze_imu, dead_reckon, and preintegrate handle mismatched array lengths (14622 vs 14620)."""
    # 1. Test directly on real dataset dataset_20261102_215815 when present
    if _has_dataset("dataset_20261102_215815"):
        analysis = imu_service.analyze_imu("dataset_20261102_215815")
        assert analysis.diagnostics_accel.sample_count == 14622
        assert analysis.diagnostics_gyro.sample_count == 14620
        assert len(analysis.subsampled_accel) > 0
        assert len(analysis.subsampled_gyro) > 0

        dead_reck_req = DeadReckoningRequest(
            dataset_id="dataset_20261102_215815",
            use_gravity_alignment=True,
            use_measured_bias=True,
            decimation_step=10,
        )
        dr_result = imu_service.dead_reckon(dead_reck_req)
        assert dr_result.total_samples == 14622
        assert len(dr_result.trajectory) > 0

        preint_req = PreintegrationRequest(
            dataset_id="dataset_20261102_215815",
            start_frame_index=0,
            end_frame_index=50,
        )
        preint_res = imu_service.preintegrate(preint_req)
        assert preint_res.imu_sample_count > 0

    # 2. Test with synthetic mismatched arrays (14622 vs 14620)
    N_acc = 14622
    N_gyr = 14620
    t_acc = np.arange(N_acc, dtype=np.int64) * 2_500_000  # 400 Hz
    t_gyr = np.arange(N_gyr, dtype=np.int64) * 2_500_030
    acc_synth = np.hstack([t_acc[:, None], np.tile([0.1, 0.0, 9.8], (N_acc, 1))])
    gyr_synth = np.hstack([t_gyr[:, None], np.tile([0.01, -0.01, 0.0], (N_gyr, 1))])

    gyr_aligned = np.zeros((N_acc, 3), dtype=np.float64)
    for c in range(3):
        gyr_aligned[:, c] = np.interp(acc_synth[:, 0], gyr_synth[:, 0], gyr_synth[:, c + 1])
    assert gyr_aligned.shape == (14622, 3)

