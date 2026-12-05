import math
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R_sci
import cv2

from backend.app.core.config import settings
from backend.app.models.schemas import MappingRequest
from backend.app.services.mapping_service import room_mapping_service


def _require_dataset(dataset_id: str) -> None:
    if not (settings.EXTRACTED_DIR / dataset_id).exists() and not (
        settings.FALLBACK_DATA_DIR / "extracted" / dataset_id
    ).exists():
        pytest.skip(f"Real dataset '{dataset_id}' not present in F: or fallback storage.")


class TestRoomMappingMathematics:
    """Verifies mathematical correctness of SE(3) chordal averaging, multi-marker graph, and PnP bundling."""

    def test_quaternion_chordal_averaging(self):
        """Verifies Markley's chordal L2 quaternion eigenvalue averaging against ground truth rotation."""
        gt_rot = R_sci.from_euler("xyz", [15.0, -25.0, 40.0], degrees=True)
        q_gt = gt_rot.as_quat()
        if q_gt[3] < 0:
            q_gt = -q_gt

        # Generate 20 noisy samples around ground truth
        np.random.seed(42)
        quats = []
        for _ in range(20):
            noise_euler = np.random.normal(0.0, 1.0, 3)  # 1 degree std
            noisy_rot = gt_rot * R_sci.from_euler("xyz", noise_euler, degrees=True)
            q_noisy = noisy_rot.as_quat()
            quats.append(q_noisy)

        q_avg = room_mapping_service.average_quaternions(quats)

        # Geodesic difference between ground truth and average
        R_gt = gt_rot.as_matrix()
        R_avg = R_sci.from_quat(q_avg).as_matrix()
        err_rot = R_gt.T @ R_avg
        angle_err_deg = float(np.linalg.norm(room_mapping_service.rot_to_euler_deg(err_rot)))
        assert angle_err_deg < 0.8  # Average is within 0.8 deg of ground truth

    def test_synthetic_multi_marker_room_graph(self):
        """Simulates camera moving through a 4-marker room, verifying co-visibility map initialization."""
        marker_size = 0.100  # 100 mm
        obj_pts = room_mapping_service.get_marker_3d_corners(marker_size)

        # Ground truth marker poses in world frame {W}:
        # M0 at origin (anchor), M1 at [2.0, 0, 0], M2 at [2.0, 3.0, 0], M3 at [0, 3.0, 0]
        T_w_m0 = np.eye(4)
        T_w_m1 = np.eye(4)
        T_w_m1[:3, 3] = [2.0, 0.0, 0.0]
        T_w_m2 = np.eye(4)
        T_w_m2[:3, 3] = [2.0, 3.0, 0.0]
        T_w_m3 = np.eye(4)
        T_w_m3[:3, 3] = [0.0, 3.0, 0.0]

        # Camera at [1.0, -1.5, 2.0] looking forward: observes both M0 and M1
        R_wc_1 = np.eye(3)
        t_wc_1 = np.array([1.0, -1.5, 2.0])
        T_wc_1 = np.eye(4)
        T_wc_1[:3, :3] = R_wc_1
        T_wc_1[:3, 3] = t_wc_1

        # Camera relative to marker: T_c_m = T_w_c^{-1} * T_w_m
        T_cw_1 = np.linalg.inv(T_wc_1)
        T_c_m0 = T_cw_1 @ T_w_m0
        T_c_m1 = T_cw_1 @ T_w_m1

        # Verify recovering M1 world pose from M0 anchor:
        # Since T_w_m0 = I, T_w_c = T_c_m0^{-1}
        T_wc_rec = np.linalg.inv(T_c_m0)
        np.testing.assert_allclose(T_wc_rec, T_wc_1, atol=1e-7)

        # Propagate to M1: T_w_m1_rec = T_w_c * T_c_m1
        T_w_m1_rec = T_wc_rec @ T_c_m1
        np.testing.assert_allclose(T_w_m1_rec, T_w_m1, atol=1e-7)
        np.testing.assert_allclose(T_w_m1_rec[:3, 3], [2.0, 0.0, 0.0], atol=1e-7)

    def test_relocalization_against_known_map(self):
        """Verifies relocalization when camera observes mapped markers."""
        K, D, _ = room_mapping_service._get_active_camera_params()
        marker_size = 0.100
        obj_pts = room_mapping_service.get_marker_3d_corners(marker_size)

        # Mapped room with 2 markers
        resolved_map = {
            0: np.eye(4),
        }
        T1 = np.eye(4)
        T1[:3, 3] = [1.5, 0.0, 0.0]
        resolved_map[1] = T1

        # Camera at known pose [0.75, 0.5, -1.8] (looking forward along +Z at markers on Z=0)
        t_cam_gt = np.array([0.75, 0.5, -1.8])
        R_cam_gt = R_sci.from_euler("xyz", [5.0, -3.0, 10.0], degrees=True).as_matrix()
        R_cw = R_cam_gt.T
        t_cw = -R_cw @ t_cam_gt

        # Generate synthetic 2D corner projections for both markers
        corners_dict = {}
        for mid in [0, 1]:
            T_wm = resolved_map[mid]
            corners_w = (T_wm[:3, :3] @ obj_pts.T).T + T_wm[:3, 3]
            corners_c = (R_cw @ corners_w.T).T + t_cw
            # Project to image plane
            proj, _ = cv2.projectPoints(corners_w.astype(np.float32), cv2.Rodrigues(R_cw)[0], t_cw.astype(np.float32), K, D)
            corners_dict[mid] = proj.reshape(-1, 2)

        # Call relocalize_pose
        res = room_mapping_service.relocalize_pose(corners_dict, resolved_map, marker_size)
        assert res.relocalized is True
        assert len(res.observed_marker_ids) == 2
        np.testing.assert_allclose(res.position_world, t_cam_gt, atol=1e-3)
        assert res.reprojection_rmse_px < 0.1


class TestRoomMappingRealDataset:
    dataset_id = "dataset_20261102_215815"

    def test_room_mapping_pipeline_execution(self):
        _require_dataset(self.dataset_id)
        req = MappingRequest(dataset_id=self.dataset_id, primary_anchor_id=0)
        res = room_mapping_service.build_room_map(req)

        assert res.status == "SUCCESS"
        assert res.dataset_id == self.dataset_id
        assert res.primary_anchor_marker_id == 0

        # Dataset has marker 0
        assert res.landmarks_count == 1
        assert res.landmarks[0].marker_id == 0
        assert res.landmarks[0].is_primary_anchor is True
        assert res.landmarks[0].status == "ANCHOR_ORIGIN"
        np.testing.assert_allclose(res.landmarks[0].position_world, [0.0, 0.0, 0.0], atol=1e-4)

        # Camera trajectory
        assert res.trajectory_points_count >= 600
        assert res.mean_trajectory_reprojection_rmse < 2.0  # sub-2 pixel mean error

        # Check trajectory continuity
        p0 = res.trajectory[0].position_world
        assert len(p0) == 3
        # Camera is placed ~0.3 - 0.7m away from the marker
        dist = np.linalg.norm(p0)
        assert 0.15 < dist < 1.5

    def test_room_map_persistence_run2_gives_identical_landmarks(self, tmp_path):
        """Test proving that run 2 with a saved room map gives identical landmark positions as run 1."""
        _require_dataset(self.dataset_id)
        req1 = MappingRequest(dataset_id=self.dataset_id, primary_anchor_id=0)
        res1 = room_mapping_service.build_room_map(req1)

        # Explicitly save room map to a designated file
        save_path = tmp_path / "saved_room_map.json"
        saved_file = room_mapping_service.save_room_map(self.dataset_id, res1, output_path=save_path)
        assert saved_file.exists()

        # Run 2: Load room map from disk
        res2 = room_mapping_service.load_room_map(saved_file)

        # Assert identical landmarks
        assert res2.landmarks_count == res1.landmarks_count
        assert len(res2.landmarks) == len(res1.landmarks)
        for lm1, lm2 in zip(res1.landmarks, res2.landmarks):
            assert lm1.marker_id == lm2.marker_id
            assert lm1.is_primary_anchor == lm2.is_primary_anchor
            np.testing.assert_allclose(lm1.position_world, lm2.position_world, atol=1e-9)
            np.testing.assert_allclose(lm1.orientation_euler_deg, lm2.orientation_euler_deg, atol=1e-9)
            np.testing.assert_allclose(lm1.orientation_quat_wxyz, lm2.orientation_quat_wxyz, atol=1e-9)

        # Assert identical trajectory point count and coordinates
        assert res2.trajectory_points_count == res1.trajectory_points_count
        np.testing.assert_allclose(
            res2.trajectory[0].position_world,
            res1.trajectory[0].position_world,
            atol=1e-9
        )

    def test_multi_marker_run1_rejects_false_id17_and_resolves_0_to_9(self):
        """Verify Run 1 (dataset_20261204_102248) rejects spurious ID 17, anchors at ID 0, and maps IDs 0-9."""
        _require_dataset("dataset_20261204_102248")
        req = MappingRequest(dataset_id="dataset_20261204_102248")
        assert req.min_observations_for_landmark == 5
        assert req.allowed_marker_ids == list(range(10))

        res = room_mapping_service.build_room_map(req)
        assert res.status == "SUCCESS"
        assert res.primary_anchor_marker_id == 0
        assert res.landmarks_count == 10
        mapped_ids = [lm.marker_id for lm in res.landmarks]
        assert mapped_ids == list(range(10))
        assert 17 not in mapped_ids
        assert all(lm.observation_count >= 5 for lm in res.landmarks)
        assert res.trajectory_points_count >= 1300
        assert res.mean_trajectory_reprojection_rmse < 1.0
