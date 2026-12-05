import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services.sync_service import sync_service


def _require_dataset(dataset_id: str) -> None:
    if not (settings.EXTRACTED_DIR / dataset_id).exists() and not (
        settings.FALLBACK_DATA_DIR / "extracted" / dataset_id
    ).exists():
        pytest.skip(f"Real dataset '{dataset_id}' not present in F: or fallback storage.")


@pytest.fixture
def client():
    return TestClient(app)


class TestCameraImuSyncReadiness:
    dataset_id = "dataset_20261102_190509"

    def test_sync_audit_clock_domains(self):
        """Verifies hardware clock domain synchronization between Camera2 REALTIME and IMU CLOCK_BOOTTIME."""
        _require_dataset(self.dataset_id)
        result = sync_service.audit_camera_imu_sync(self.dataset_id)
        assert result.dataset_id == self.dataset_id
        assert result.synchronization_status == "HARDWARE_ALIGNED_MONOTONIC"
        assert result.synchronization_confidence == "HIGH"

        audit = result.clock_audit
        assert audit.camera_timestamp_source == "REALTIME"
        assert audit.camera_hardware_level == "LEVEL_3"
        assert "BOOTTIME" in audit.imu_clock_source
        assert audit.is_hardware_synchronized is True
        assert audit.total_frames_count == 619
        assert audit.overlapping_frames_count == 618
        assert audit.overlap_ratio_percent > 99.0
        assert audit.overlap_duration_s > 20.0
        assert audit.empirical_hal_latency_ms is not None
        assert audit.empirical_hal_latency_ms > 0.0

    def test_sync_bracket_and_interpolation_stats(self):
        """Verifies high-rate IMU bracketing ensuring valid inter-frame kinematics interpolation."""
        _require_dataset(self.dataset_id)
        result = sync_service.audit_camera_imu_sync(self.dataset_id)
        bracket = result.bracket_stats
        # At ~397 Hz IMU rate, camera exposure distance to nearest IMU sample must be < 3 ms
        assert bracket.median_bracket_distance_ms < 2.0
        assert bracket.max_bracket_distance_ms < 3.0
        assert bracket.std_bracket_distance_ms < 1.0
        assert bracket.interpolation_feasibility == "SUITABLE_LINEAR_SLERP"
        assert bracket.exposure_time_ms > 0.0

    def test_extrinsics_not_calibrated_zero_fabrication(self):
        """Strictly verifies that camera-to-IMU extrinsics are reported NOT_CALIBRATED without fabrication."""
        _require_dataset(self.dataset_id)
        result = sync_service.audit_camera_imu_sync(self.dataset_id)
        extrinsics = result.extrinsics

        assert extrinsics.status == "NOT_CALIBRATED"
        assert extrinsics.R_c_b is None
        assert extrinsics.t_c_b is None
        assert extrinsics.calibration_method == "NONE"
        assert extrinsics.readiness_for_fusion == "BLOCKED_AWAITING_PHYSICAL_CALIBRATION"
        assert len(extrinsics.prerequisites_missing) >= 2
        assert any("hand-eye" in p.lower() or "calibration" in p.lower() for p in extrinsics.prerequisites_missing)

        # Check coordinate conventions documented
        assert "OPENCV" in extrinsics.camera_frame_convention
        assert "ANDROID" in extrinsics.imu_frame_convention

        # Warnings must explicitly mention uncalibrated extrinsics
        assert any("extrinsic" in w.lower() for w in result.warnings)

    def test_sync_readiness_api_endpoints(self, client):
        """Tests FastAPI endpoints for sync readiness audit."""
        _require_dataset(self.dataset_id)
        res1 = client.get(f"/api/v1/calibration/{self.dataset_id}/sync-readiness")
        assert res1.status_code == 200
        data1 = res1.json()
        assert data1["synchronization_status"] == "HARDWARE_ALIGNED_MONOTONIC"
        assert data1["extrinsics"]["status"] == "NOT_CALIBRATED"
        assert data1["extrinsics"]["R_c_b"] is None
        assert data1["clock_audit"]["is_hardware_synchronized"] is True

        res2 = client.get(f"/api/v1/calibration/{self.dataset_id}/camera-imu-sync")
        assert res2.status_code == 200
        assert res2.json()["dataset_id"] == self.dataset_id

    def test_sync_nonexistent_dataset_404(self, client):
        """Verifies 404 response on unknown dataset."""
        res = client.get("/api/v1/calibration/non_existent_dataset_9999/sync-readiness")
        assert res.status_code == 404

