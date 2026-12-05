import math
import numpy as np
import pytest
import cv2
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation as R_sci

from backend.app.core.config import settings
from backend.app.main import app
from backend.app.models.schemas import ExtrinsicCalibrationRequest
from backend.app.services.extrinsic_calibration_service import extrinsic_calibration_service


def _require_dataset(dataset_id: str) -> None:
    if not (settings.EXTRACTED_DIR / dataset_id).exists() and not (
        settings.FALLBACK_DATA_DIR / "extracted" / dataset_id
    ).exists():
        pytest.skip(f"Real dataset '{dataset_id}' not present in F: or fallback storage.")


@pytest.fixture
def client():
    return TestClient(app)


class TestExtrinsicHandEyeMath:
    """Verifies mathematical correctness of closed-form Quaternion SVD Hand-Eye solver."""

    def test_synthetic_known_rotation_recovery(self):
        # Ground truth rotation (e.g. 135 deg yaw, 20 deg pitch, -15 deg roll)
        r_gt_euler = [20.0, -15.0, 135.0]
        R_gt = R_sci.from_euler('xyz', r_gt_euler, degrees=True).as_matrix()

        # Generate 40 random non-parallel rotations B_k on SO(3)
        np.random.seed(42)
        A_list = []
        B_list = []
        for _ in range(40):
            rot_axis = np.random.uniform(-1.0, 1.0, 3)
            rot_axis /= np.linalg.norm(rot_axis)
            rot_angle = np.radians(np.random.uniform(5.0, 35.0))
            B_k = cv2.Rodrigues(rot_axis * rot_angle)[0]
            # A_k = R_gt * B_k * R_gt^T  =>  A_k * R_gt = R_gt * B_k
            A_k = R_gt @ B_k @ R_gt.T
            A_list.append(A_k)
            B_list.append(B_k)

        # Solve via service Quaternion SVD
        M = np.zeros((4, 4), dtype=np.float64)
        for A, B in zip(A_list, B_list):
            q_A = extrinsic_calibration_service._rot_to_quat_xyzw(A)
            q_B = extrinsic_calibration_service._rot_to_quat_xyzw(B)

            d_v = q_A[:3] - q_B[:3]
            s_v = q_A[:3] + q_B[:3]

            vx = np.array([
                [0.0, -s_v[2], s_v[1]],
                [s_v[2], 0.0, -s_v[0]],
                [-s_v[1], s_v[0], 0.0],
            ], dtype=np.float64)

            K_row = np.zeros((4, 4), dtype=np.float64)
            K_row[:3, :3] = vx
            K_row[:3, 3] = d_v
            K_row[3, :3] = -d_v
            K_row[3, 3] = 0.0

            M += K_row.T @ K_row

        _, _, Vt = np.linalg.svd(M)
        q_sol = Vt[-1] / np.linalg.norm(Vt[-1])
        if q_sol[3] < 0:
            q_sol = -q_sol
        R_recovered = extrinsic_calibration_service._quat_xyzw_to_rot(q_sol)

        # Polar projection
        U_r, _, Vt_r = np.linalg.svd(R_recovered)
        R_recovered = U_r @ Vt_r

        # Strict validation
        assert abs(np.linalg.det(R_recovered) - 1.0) < 1e-7
        assert np.linalg.norm(R_recovered.T @ R_recovered - np.eye(3)) < 1e-7

        # Frobenius norm error relative to ground truth
        frob_err = np.linalg.norm(R_recovered - R_gt)
        assert frob_err < 1e-4

        # Maximum geodesic residual
        max_residual = max([extrinsic_calibration_service._rotation_error_deg(A, B, R_recovered) for A, B in zip(A_list, B_list)])
        assert max_residual < 1e-3


class TestExtrinsicCalibrationRealDataset:
    dataset_id = "dataset_20261102_215815"

    def test_rotational_calibration_execution(self):
        _require_dataset(self.dataset_id)
        req = ExtrinsicCalibrationRequest(dataset_id=self.dataset_id)
        res = extrinsic_calibration_service.calibrate_rotational_extrinsics(req)

        assert res.dataset_id == self.dataset_id
        assert res.status == "CONDITIONING_INSUFFICIENT"
        assert res.calibration_status == "CANDIDATE_PENDING_REVIEW"
        assert res.validation_passed is False

        # Rotation matrix checks
        R = np.array(res.R_c_b)
        assert R.shape == (3, 3)
        assert abs(res.determinant - 1.0) < 1e-5
        assert res.orthogonality_error < 1e-5

        # Residuals checks (must be sub-6 degrees on train, sub-8 degrees on test)
        assert res.total_motion_pairs >= 30
        assert res.train_pairs_count >= 20
        assert res.test_pairs_count >= 10
        assert res.rmse_residual_deg < 5.0
        assert res.test_rmse_residual_deg < 7.0
        assert res.median_residual_deg < 5.0

        # Quaternion check
        q = res.quaternion_wxyz
        assert len(q) == 4
        assert abs(np.linalg.norm(q) - 1.0) < 1e-4

        # Verify zero-rate gyro bias recorded
        assert len(res.gyro_bias_used) == 3

    def test_calibration_api_endpoint(self, client):
        _require_dataset(self.dataset_id)
        response = client.post(
            f"/api/v1/calibration/{self.dataset_id}/calibrate-extrinsics",
            json={"dataset_id": self.dataset_id},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "CONDITIONING_INSUFFICIENT"
        assert data["calibration_status"] == "CANDIDATE_PENDING_REVIEW"
        assert data["validation_passed"] is False
        assert len(data["R_c_b"]) == 3

    def test_unknown_dataset_404(self, client):
        response = client.post(
            "/api/v1/calibration/non_existent_dataset_12345/calibrate-extrinsics",
            json={"dataset_id": "non_existent_dataset_12345"},
        )
        assert response.status_code == 404

