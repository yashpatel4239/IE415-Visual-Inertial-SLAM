import math
import numpy as np
import pytest
import cv2
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.main import app
from backend.app.services.visual_odometry_service import visual_odometry_service
from backend.app.models.schemas import VisualOdometryRequest


def _require_dataset(dataset_id: str) -> None:
    if not (settings.EXTRACTED_DIR / dataset_id).exists() and not (
        settings.FALLBACK_DATA_DIR / "extracted" / dataset_id
    ).exists():
        pytest.skip(f"Real dataset '{dataset_id}' not present in F: or fallback storage.")


@pytest.fixture
def client():
    return TestClient(app)


class TestVisualOdometryMath:
    """Rigorous mathematical verification of Essential Matrix decomposition and Triangulation."""

    def test_essential_matrix_and_cheirality_synthetic(self):
        """Validates 5-point Essential Matrix estimation and pose recovery with synthetic known geometry."""
        # Camera intrinsics K (synthetic pinhole)
        fx, fy, cx, cy = 1000.0, 1000.0, 960.0, 540.0
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

        # Ground truth rotation (5 deg yaw about Y) and translation (unit step along X-Z)
        angle = math.radians(5.0)
        R_gt = np.array([
            [math.cos(angle), 0, math.sin(angle)],
            [0, 1, 0],
            [-math.sin(angle), 0, math.cos(angle)],
        ])
        t_gt = np.array([[0.8], [0.0], [0.6]])  # norm = 1.0

        # Generate 50 random 3D points in front of both cameras (Z in [2, 10] m)
        np.random.seed(42)
        pts3d_gt = np.random.uniform(low=[-2.0, -1.5, 2.0], high=[2.0, 1.5, 8.0], size=(50, 3))

        # Project to Camera 0 (origin)
        pts0_proj = (K @ pts3d_gt.T).T
        pts0_pix = pts0_proj[:, :2] / pts0_proj[:, 2:3]

        # Project to Camera 1 (R_gt, t_gt)
        pts3d_cam1 = (R_gt @ pts3d_gt.T + t_gt).T
        pts1_proj = (K @ pts3d_cam1.T).T
        pts1_pix = pts1_proj[:, :2] / pts1_proj[:, 2:3]

        # Normalized coordinates
        pts0_norm = cv2.undistortPoints(pts0_pix.reshape(-1, 1, 2), K, None).reshape(-1, 2)
        pts1_norm = cv2.undistortPoints(pts1_pix.reshape(-1, 1, 2), K, None).reshape(-1, 2)

        # Estimate Essential Matrix
        E, mask = cv2.findEssentialMat(
            pts0_norm, pts1_norm, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999, threshold=0.001
        )
        assert E is not None
        assert np.sum(mask) >= 40

        # Recover pose with cheirality check
        num_valid, R_est, t_est, mask_pose = cv2.recoverPose(
            E, pts0_norm, pts1_norm, focal=1.0, pp=(0.0, 0.0), mask=mask
        )
        assert num_valid >= 40

        # Rotation error Frobenius norm
        r_err = np.linalg.norm(R_est - R_gt)
        assert r_err < 1e-2

        # Translation direction error (cosine similarity)
        cos_sim = float(np.dot(t_est.flatten(), t_gt.flatten()))
        assert cos_sim > 0.99

        # Triangulate points
        P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
        P1 = np.hstack([R_est, t_est])
        pts4d = cv2.triangulatePoints(P0, P1, pts0_norm.T, pts1_norm.T)
        w_safe = np.where(np.abs(pts4d[3:4]) > 1e-8, pts4d[3:4], 1e-8)
        pts3d_est = (pts4d[:3] / w_safe).T

        # Verify positive depth
        assert np.all(pts3d_est[:, 2] > 0)
        # Check scale ratio consistency
        scale_ratios = pts3d_gt[:, 2] / pts3d_est[:, 2]
        assert np.std(scale_ratios) < 0.05  # Structure preserved up to single global unobservable scale

    def test_rot_to_quaternion_and_euler(self):
        """Verifies rotation conversions to unit quaternion and Euler angles."""
        R_identity = np.eye(3)
        q = visual_odometry_service.rot_to_quaternion(R_identity)
        assert q == [1.0, 0.0, 0.0, 0.0]
        euler = visual_odometry_service.rot_to_euler_deg(R_identity)
        assert euler == [0.0, 0.0, 0.0]

        # 90 deg around Z
        R_z90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
        euler_z90 = visual_odometry_service.rot_to_euler_deg(R_z90)
        assert abs(euler_z90[2] - 90.0) < 1e-2


class TestVisualOdometryRealDataset:
    """Tests VO on recorded real dataset dataset_20261102_190509."""

    dataset_id = "dataset_20261102_190509"

    def test_insufficient_parallax_same_frame(self):
        """Verifies safe rejection when comparing frame to itself."""
        _require_dataset(self.dataset_id)
        res = visual_odometry_service.estimate_relative_pose(
            dataset_id=self.dataset_id,
            frame_idx_0=0,
            frame_idx_1=0,
            min_parallax_px=2.0,
        )
        assert res.status == "INSUFFICIENT_PARALLAX"
        assert res.scale_status == "UNSCALED_RELATIVE"
        assert res.inliers_count == 0

    def test_relative_pose_with_parallax(self):
        """Verifies 5-point Essential Matrix estimation on frame pair with adequate baseline."""
        _require_dataset(self.dataset_id)
        res = visual_odometry_service.estimate_relative_pose(
            dataset_id=self.dataset_id,
            frame_idx_0=0,
            frame_idx_1=10,
            max_features=300,
            min_parallax_px=2.0,
        )
        assert res.status == "SUCCESS"
        assert res.scale_status == "UNSCALED_RELATIVE"
        assert res.tracked_features_count > 50
        assert res.inliers_count >= 15
        assert res.triangulated_points_count >= 15
        assert res.mean_reprojection_error_px < 2.0  # Sub-pixel or near-pixel accuracy
        # Unit translation check
        t_norm = np.linalg.norm(res.translation_unit_vector)
        assert abs(t_norm - 1.0) < 1e-3
        # Quaternion unit check
        q_norm = np.linalg.norm(res.rotation_quaternion_wxyz)
        assert abs(q_norm - 1.0) < 1e-3
        # Active calibration profile was used
        assert res.calibration_id_used is not None
        assert "calib_" in res.calibration_id_used

    def test_sequence_tracking(self):
        """Verifies sequential keyframe tracking and trajectory accumulation."""
        _require_dataset(self.dataset_id)
        req = VisualOdometryRequest(
            dataset_id=self.dataset_id,
            start_frame=0,
            end_frame=30,
            min_parallax_px=8.0,
            max_frame_gap=10,
        )
        traj_res = visual_odometry_service.track_sequence(req)
        assert traj_res.dataset_id == self.dataset_id
        assert traj_res.scale_status == "UNSCALED_RELATIVE"
        assert "MONOCULAR SCALE NOTICE" in traj_res.scale_disclaimer
        assert traj_res.keyframes_count >= 2
        assert len(traj_res.trajectory) == traj_res.keyframes_count
        assert traj_res.trajectory[0].position == [0.0, 0.0, 0.0]
        assert traj_res.tracking_quality in ("HIGH", "ACCEPTABLE")


class TestVisualOdometryApiEndpoints:
    """Tests FastAPI endpoints for relative pose and visual odometry sequence."""

    dataset_id = "dataset_20261102_190509"

    def test_get_relative_pose_endpoint(self, client):
        _require_dataset(self.dataset_id)
        response = client.get(
            f"/api/v1/vision/{self.dataset_id}/relative-pose",
            params={"frame_0": 0, "frame_1": 10, "max_features": 250},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "SUCCESS"
        assert data["scale_status"] == "UNSCALED_RELATIVE"
        assert data["inliers_count"] >= 15
        assert len(data["translation_unit_vector"]) == 3
        assert len(data["rotation_euler_deg"]) == 3

    def test_post_visual_odometry_endpoint(self, client):
        _require_dataset(self.dataset_id)
        payload = {
            "dataset_id": self.dataset_id,
            "start_frame": 0,
            "end_frame": 25,
            "min_parallax_px": 8.0,
            "max_frame_gap": 10,
            "max_features": 250,
        }
        response = client.post(
            f"/api/v1/vision/{self.dataset_id}/visual-odometry",
            json=payload,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["scale_status"] == "UNSCALED_RELATIVE"
        assert data["keyframes_count"] >= 2
        assert len(data["trajectory"]) >= 2
        assert "MONOCULAR SCALE NOTICE" in data["scale_disclaimer"]

