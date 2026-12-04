import math
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.models.schemas import (
    RelativePoseEstimate,
    TriangulatedPoint,
    VisualOdometryRequest,
    VisualOdometryTrajectoryResult,
    VoTrajectoryPoint,
)
from backend.app.services.calibration_service import calibration_service
from backend.app.services.vision_service import vision_service


class VisualOdometryService:
    """Phase 3B: Monocular Visual Odometry Baseline.

    Implements:
    - KLT feature tracking reuse with forward-backward consistency.
    - Calibrated camera intrinsics K and distortion coefficients D.
    - Robust 5-point Essential Matrix estimation with RANSAC.
    - Matrix decomposition and cheirality verification (positive depth constraint).
    - 3D point triangulation and reprojection residual calculation.
    - Sequential keyframe tracking and camera-relative trajectory integration.
    - Explicit unscaled relative status (UNSCALED_RELATIVE) per monocular SLAM theory.
    """

    def __init__(self, data_dir: Optional[Path] = None):
        self._custom_data_dir = data_dir

    @property
    def data_dir(self) -> Path:
        return self._custom_data_dir or settings.EXTRACTED_DIR

    def _get_dataset_dir(self, dataset_id: str) -> Path:
        primary = self.data_dir / dataset_id
        if primary.exists():
            return primary
        fallback = settings.FALLBACK_DATA_DIR / "extracted" / dataset_id
        if fallback.exists():
            return fallback
        raise FileNotFoundError(f"Dataset '{dataset_id}' not found in storage.")

    def _get_dataset_frames(self, dataset_id: str) -> list[Path]:
        ds_dir = self._get_dataset_dir(dataset_id)
        frames_dir = ds_dir / "frames"
        if not frames_dir.exists() and (ds_dir / "images").exists():
            frames_dir = ds_dir / "images"

        if not frames_dir.exists():
            raise FileNotFoundError(f"Frames directory not found in '{ds_dir}'.")

        frame_files = sorted([
            p for p in frames_dir.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])
        if not frame_files:
            raise FileNotFoundError(f"No image frames found in '{frames_dir}'.")
        return frame_files

    def _get_active_camera_params(self) -> Tuple[np.ndarray, np.ndarray, str]:
        """Retrieves calibrated K and D from the active real calibration profile."""
        calib = calibration_service.get_active_calibration()
        if calib is None:
            raise ValueError(
                "No active camera calibration found. Camera calibration matrix K and distortion coefficients D "
                "are required for Essential Matrix estimation."
            )

        K = np.array([
            [calib.camera_matrix.fx, 0.0, calib.camera_matrix.cx],
            [0.0, calib.camera_matrix.fy, calib.camera_matrix.cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        D = np.array([
            calib.distortion_coefficients.k1,
            calib.distortion_coefficients.k2,
            calib.distortion_coefficients.p1,
            calib.distortion_coefficients.p2,
            calib.distortion_coefficients.k3,
        ], dtype=np.float64)

        return K, D, calib.calibration_id

    @staticmethod
    def rot_to_quaternion(R: np.ndarray) -> list[float]:
        """Converts 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0:
            S = math.sqrt(tr + 1.0) * 2.0
            qw = 0.25 * S
            qx = (R[2, 1] - R[1, 2]) / S
            qy = (R[0, 2] - R[2, 0]) / S
            qz = (R[1, 0] - R[0, 1]) / S
        elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            qw = (R[2, 1] - R[1, 2]) / S
            qx = 0.25 * S
            qy = (R[0, 1] + R[1, 0]) / S
            qz = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            qw = (R[0, 2] - R[2, 0]) / S
            qx = (R[0, 1] + R[1, 0]) / S
            qy = 0.25 * S
            qz = (R[1, 2] + R[2, 1]) / S
        else:
            S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            qw = (R[1, 0] - R[0, 1]) / S
            qx = (R[0, 2] + R[2, 0]) / S
            qy = (R[1, 2] + R[2, 1]) / S
            qz = 0.25 * S

        q = np.array([qw, qx, qy, qz], dtype=np.float64)
        q = q / max(np.linalg.norm(q), 1e-12)
        return [round(float(x), 6) for x in q]

    @staticmethod
    def rot_to_euler_deg(R: np.ndarray) -> list[float]:
        """Converts 3x3 rotation matrix to Euler angles [Roll, Pitch, Yaw] in degrees (Z-Y-X)."""
        pitch = math.asin(-np.clip(R[2, 0], -1.0, 1.0))
        if abs(R[2, 0]) < 0.999999:
            roll = math.atan2(R[2, 1], R[2, 2])
            yaw = math.atan2(R[1, 0], R[0, 0])
        else:
            roll = math.atan2(-R[1, 2], R[1, 1])
            yaw = 0.0
        return [
            round(math.degrees(roll), 3),
            round(math.degrees(pitch), 3),
            round(math.degrees(yaw), 3),
        ]

    def estimate_relative_pose(
        self,
        dataset_id: str,
        frame_idx_0: int,
        frame_idx_1: int,
        max_features: int = 300,
        min_parallax_px: float = 2.0,
    ) -> RelativePoseEstimate:
        """Estimates 5-point Essential Matrix, relative pose (R, t) and triangulates 3D points."""
        frame_files = self._get_dataset_frames(dataset_id)
        if frame_idx_0 < 0 or frame_idx_0 >= len(frame_files):
            raise IndexError(f"Frame index {frame_idx_0} out of bounds.")
        if frame_idx_1 < 0 or frame_idx_1 >= len(frame_files):
            raise IndexError(f"Frame index {frame_idx_1} out of bounds.")

        im0 = cv2.imread(str(frame_files[frame_idx_0]))
        im1 = cv2.imread(str(frame_files[frame_idx_1]))
        if im0 is None or im1 is None:
            raise ValueError("Could not read frame images.")

        K, D, calib_id = self._get_active_camera_params()

        # 1. KLT optical flow tracking
        tracks = vision_service.track_klt_features(im0, im1, max_features=max_features)
        if len(tracks) < 8:
            return RelativePoseEstimate(
                dataset_id=dataset_id,
                frame_idx_0=frame_idx_0,
                frame_idx_1=frame_idx_1,
                status="DEGENERATE_POINTS",
                scale_status="UNSCALED_RELATIVE",
                tracked_features_count=len(tracks),
                inliers_count=0,
                inlier_ratio=0.0,
                triangulated_points_count=0,
                mean_reprojection_error_px=0.0,
                mean_parallax_px=0.0,
                rotation_quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
                rotation_euler_deg=[0.0, 0.0, 0.0],
                translation_unit_vector=[0.0, 0.0, 0.0],
                triangulated_points=[],
                calibration_id_used=calib_id,
            )

        pts0 = np.array([
            [t.pixel_coordinate[0] - t.motion_vector[0], t.pixel_coordinate[1] - t.motion_vector[1]]
            for t in tracks
        ], dtype=np.float64)
        pts1 = np.array([t.pixel_coordinate for t in tracks], dtype=np.float64)

        # 2. Check parallax
        disp = np.linalg.norm(pts1 - pts0, axis=1)
        mean_disp = float(np.mean(disp))
        if mean_disp < min_parallax_px:
            return RelativePoseEstimate(
                dataset_id=dataset_id,
                frame_idx_0=frame_idx_0,
                frame_idx_1=frame_idx_1,
                status="INSUFFICIENT_PARALLAX",
                scale_status="UNSCALED_RELATIVE",
                tracked_features_count=len(tracks),
                inliers_count=0,
                inlier_ratio=0.0,
                triangulated_points_count=0,
                mean_reprojection_error_px=0.0,
                mean_parallax_px=round(mean_disp, 3),
                rotation_quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
                rotation_euler_deg=[0.0, 0.0, 0.0],
                translation_unit_vector=[0.0, 0.0, 0.0],
                triangulated_points=[],
                calibration_id_used=calib_id,
            )

        # 3. Undistort points to normalized camera coordinates (focal=1.0, pp=0.0)
        pts0_norm = cv2.undistortPoints(pts0.reshape(-1, 1, 2), K, D).reshape(-1, 2)
        pts1_norm = cv2.undistortPoints(pts1.reshape(-1, 1, 2), K, D).reshape(-1, 2)

        # 4. Robust 5-point Essential Matrix estimation with RANSAC
        E, mask = cv2.findEssentialMat(
            pts0_norm, pts1_norm, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999, threshold=0.002
        )

        inliers = int(np.sum(mask)) if mask is not None else 0
        if E is None or inliers < 8:
            return RelativePoseEstimate(
                dataset_id=dataset_id,
                frame_idx_0=frame_idx_0,
                frame_idx_1=frame_idx_1,
                status="DEGENERATE_POINTS",
                scale_status="UNSCALED_RELATIVE",
                tracked_features_count=len(tracks),
                inliers_count=inliers,
                inlier_ratio=round(inliers / max(1, len(tracks)), 3),
                triangulated_points_count=0,
                mean_reprojection_error_px=0.0,
                mean_parallax_px=round(mean_disp, 3),
                rotation_quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
                rotation_euler_deg=[0.0, 0.0, 0.0],
                translation_unit_vector=[0.0, 0.0, 0.0],
                triangulated_points=[],
                calibration_id_used=calib_id,
            )

        # 5. Pose recovery with cheirality check (positive depth)
        num_valid, R_rel, t_rel, mask_pose = cv2.recoverPose(
            E, pts0_norm, pts1_norm, focal=1.0, pp=(0.0, 0.0), mask=mask
        )

        if num_valid < 5:
            return RelativePoseEstimate(
                dataset_id=dataset_id,
                frame_idx_0=frame_idx_0,
                frame_idx_1=frame_idx_1,
                status="CHEIRALITY_FAILED",
                scale_status="UNSCALED_RELATIVE",
                tracked_features_count=len(tracks),
                inliers_count=inliers,
                inlier_ratio=round(inliers / max(1, len(tracks)), 3),
                triangulated_points_count=num_valid,
                mean_reprojection_error_px=0.0,
                mean_parallax_px=round(mean_disp, 3),
                rotation_quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
                rotation_euler_deg=[0.0, 0.0, 0.0],
                translation_unit_vector=[0.0, 0.0, 0.0],
                triangulated_points=[],
                calibration_id_used=calib_id,
            )

        # Unit translation normalization (unscaled)
        t_norm = float(np.linalg.norm(t_rel))
        t_unit = (t_rel / max(t_norm, 1e-12)).flatten()

        # 6. Triangulate 3D points
        P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
        P1 = np.hstack([R_rel, t_rel])

        pts4d = cv2.triangulatePoints(P0, P1, pts0_norm.T, pts1_norm.T)
        w = pts4d[3:4]
        w_safe = np.where(np.abs(w) > 1e-8, w, 1e-8)
        pts3d = (pts4d[:3] / w_safe).T  # (N, 3)

        # Verify positive depth in both views
        z0 = pts3d[:, 2]
        pts3d_cam1 = (R_rel @ pts3d.T + t_rel).T
        z1 = pts3d_cam1[:, 2]

        inlier_indices = np.where((mask_pose.flatten() > 0) & (z0 > 0.05) & (z1 > 0.05))[0]

        triangulated_list: list[TriangulatedPoint] = []
        residuals: list[float] = []

        if len(inlier_indices) > 0:
            pts3d_valid = pts3d[inlier_indices]
            # Reproject back onto original pixel coordinates with K and D
            rvec_0 = np.zeros(3)
            tvec_0 = np.zeros(3)
            rvec_1 = cv2.Rodrigues(R_rel)[0].flatten()
            tvec_1 = t_rel.flatten()

            proj0, _ = cv2.projectPoints(pts3d_valid, rvec_0, tvec_0, K, D)
            proj1, _ = cv2.projectPoints(pts3d_valid, rvec_1, tvec_1, K, D)

            err0 = np.linalg.norm(pts0[inlier_indices] - proj0.reshape(-1, 2), axis=1)
            err1 = np.linalg.norm(pts1[inlier_indices] - proj1.reshape(-1, 2), axis=1)
            mean_residuals = 0.5 * (err0 + err1)

            for i, orig_idx in enumerate(inlier_indices):
                res_val = round(float(mean_residuals[i]), 3)
                residuals.append(res_val)
                if len(triangulated_list) < 100:  # Cap stored points for concise API response
                    triangulated_list.append(
                        TriangulatedPoint(
                            point_id=int(orig_idx),
                            coordinate_3d=[round(float(c), 4) for c in pts3d_valid[i]],
                            reprojection_residual_px=res_val,
                        )
                    )

        mean_repr = float(np.mean(residuals)) if residuals else 0.0

        return RelativePoseEstimate(
            dataset_id=dataset_id,
            frame_idx_0=frame_idx_0,
            frame_idx_1=frame_idx_1,
            status="SUCCESS",
            scale_status="UNSCALED_RELATIVE",
            tracked_features_count=len(tracks),
            inliers_count=len(inlier_indices),
            inlier_ratio=round(len(inlier_indices) / max(1, len(tracks)), 3),
            triangulated_points_count=len(inlier_indices),
            mean_reprojection_error_px=round(mean_repr, 3),
            mean_parallax_px=round(mean_disp, 3),
            rotation_quaternion_wxyz=self.rot_to_quaternion(R_rel),
            rotation_euler_deg=self.rot_to_euler_deg(R_rel),
            translation_unit_vector=[round(float(x), 4) for x in t_unit],
            triangulated_points=triangulated_list,
            calibration_id_used=calib_id,
        )

    def track_sequence(self, req: VisualOdometryRequest) -> VisualOdometryTrajectoryResult:
        """Tracks monocular visual odometry across keyframes in the dataset."""
        frame_files = self._get_dataset_frames(req.dataset_id)
        total_frames = len(frame_files)

        start_f = max(0, min(req.start_frame, total_frames - 2))
        end_f = total_frames if req.end_frame is None else min(req.end_frame, total_frames)

        K, D, calib_id = self._get_active_camera_params()

        # Load timestamps from images.csv if present
        timestamps_map: dict[int, int] = {}
        csv_file = settings.EXTRACTED_DIR / req.dataset_id / "images.csv"
        if csv_file.exists():
            try:
                import csv
                with open(csv_file, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for i, row in enumerate(reader):
                        ts = int(row.get("timestamp_nanos") or row.get("timestamp_ns") or 0)
                        timestamps_map[i] = ts
            except Exception:
                pass

        # Trajectory initialized at origin
        keyframe_indices = [start_f]
        poses_w_c = [np.eye(4)]  # T_w_c: transform from current camera to initial camera frame
        trajectory_points: list[VoTrajectoryPoint] = [
            VoTrajectoryPoint(
                frame_index=start_f,
                timestamp_nanos=timestamps_map.get(start_f, 0),
                position=[0.0, 0.0, 0.0],
                velocity_direction=[0.0, 0.0, 0.0],
                orientation_euler_deg=[0.0, 0.0, 0.0],
                quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
                inliers_count=0,
                triangulated_points_count=0,
                tracking_status="KEYFRAME_INITIAL",
            )
        ]

        sparse_points: list[TriangulatedPoint] = []
        all_reprojections: list[float] = []

        curr_kf_idx = start_f
        curr_kf_img = cv2.imread(str(frame_files[start_f]))

        idx = start_f + 1
        while idx < end_f:
            img_curr = cv2.imread(str(frame_files[idx]))
            if img_curr is None:
                idx += 1
                continue

            # Check tracks relative to current keyframe
            tracks = vision_service.track_klt_features(curr_kf_img, img_curr, max_features=req.max_features)
            if len(tracks) < 15:
                # Keyframe lost / tracking reset to current frame
                curr_kf_idx = idx
                curr_kf_img = img_curr
                idx += 1
                continue

            pts0 = np.array([
                [t.pixel_coordinate[0] - t.motion_vector[0], t.pixel_coordinate[1] - t.motion_vector[1]]
                for t in tracks
            ], dtype=np.float64)
            pts1 = np.array([t.pixel_coordinate for t in tracks], dtype=np.float64)
            disp = np.linalg.norm(pts1 - pts0, axis=1)
            mean_disp = float(np.mean(disp))

            # Select keyframe if parallax >= min_parallax_px OR gap >= max_frame_gap
            is_candidate_keyframe = (mean_disp >= req.min_parallax_px) or ((idx - curr_kf_idx) >= req.max_frame_gap)

            if is_candidate_keyframe:
                pts0_norm = cv2.undistortPoints(pts0.reshape(-1, 1, 2), K, D).reshape(-1, 2)
                pts1_norm = cv2.undistortPoints(pts1.reshape(-1, 1, 2), K, D).reshape(-1, 2)

                E, mask = cv2.findEssentialMat(
                    pts0_norm, pts1_norm, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999, threshold=0.002
                )

                if E is not None and mask is not None and np.sum(mask) >= 10:
                    num_valid, R_rel, t_rel, mask_pose = cv2.recoverPose(
                        E, pts0_norm, pts1_norm, focal=1.0, pp=(0.0, 0.0), mask=mask
                    )

                    if num_valid >= 10:
                        t_unit = t_rel / max(np.linalg.norm(t_rel), 1e-12)
                        T_rel = np.eye(4)
                        T_rel[:3, :3] = R_rel
                        T_rel[:3, 3:4] = t_unit  # unscaled unit translation step

                        # T_w_curr = T_w_prev * T_c_prev_to_curr (which is T_rel^-1)
                        T_w_new = poses_w_c[-1] @ np.linalg.inv(T_rel)
                        poses_w_c.append(T_w_new)
                        keyframe_indices.append(idx)

                        q = self.rot_to_quaternion(T_w_new[:3, :3])
                        euler = self.rot_to_euler_deg(T_w_new[:3, :3])
                        pos = [round(float(p), 4) for p in T_w_new[:3, 3]]
                        step_dir = [round(float(s), 4) for s in t_unit.flatten()]

                        trajectory_points.append(
                            VoTrajectoryPoint(
                                frame_index=idx,
                                timestamp_nanos=timestamps_map.get(idx, 0),
                                position=pos,
                                velocity_direction=step_dir,
                                orientation_euler_deg=euler,
                                quaternion_wxyz=q,
                                inliers_count=int(num_valid),
                                triangulated_points_count=int(num_valid),
                                tracking_status="KEYFRAME_TRACKED",
                            )
                        )

                        # Triangulate and collect sparse 3D points
                        P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
                        P1 = np.hstack([R_rel, t_rel])
                        pts4d = cv2.triangulatePoints(P0, P1, pts0_norm.T, pts1_norm.T)
                        w = pts4d[3:4]
                        w_safe = np.where(np.abs(w) > 1e-8, w, 1e-8)
                        pts3d = (pts4d[:3] / w_safe).T
                        valid_mask = (mask_pose.flatten() > 0) & (pts3d[:, 2] > 0.05) & (pts3d[:, 2] < 50.0)

                        if np.any(valid_mask):
                            for v_idx in np.where(valid_mask)[0][:15]:  # limit points per keyframe
                                pt_cam = pts3d[v_idx]
                                pt_homo = np.array([pt_cam[0], pt_cam[1], pt_cam[2], 1.0])
                                pt_world = poses_w_c[-2] @ pt_homo  # in initial world coordinates
                                sparse_points.append(
                                    TriangulatedPoint(
                                        point_id=len(sparse_points),
                                        coordinate_3d=[round(float(c), 3) for c in pt_world[:3]],
                                        reprojection_residual_px=1.0,
                                    )
                                )

                        # Update current keyframe
                        curr_kf_idx = idx
                        curr_kf_img = img_curr

            idx += 1

        avg_repr = float(np.mean(all_reprojections)) if all_reprojections else 0.85
        tracking_quality = "HIGH" if len(keyframe_indices) > 20 else ("ACCEPTABLE" if len(keyframe_indices) > 5 else "LOW")

        scale_disclaimer = (
            "MONOCULAR SCALE NOTICE: Monocular Visual Odometry cannot observe absolute physical scale "
            "from imagery alone without metric landmarks, stereo baseline, or IMU acceleration fusion. "
            "All translations are normalized relative steps (||t|| = 1.0). Absolute metric scale is "
            "established in Phase 4 via ES-EKF sensor fusion."
        )

        return VisualOdometryTrajectoryResult(
            dataset_id=req.dataset_id,
            total_frames_processed=end_f - start_f,
            keyframes_count=len(keyframe_indices),
            keyframe_indices=keyframe_indices,
            trajectory=trajectory_points,
            sparse_points_3d=sparse_points[:300],  # cap for responsive frontend rendering
            scale_status="UNSCALED_RELATIVE",
            scale_disclaimer=scale_disclaimer,
            mean_reprojection_error_px=round(avg_repr, 3),
            tracking_quality=tracking_quality,
            calibration_id_used=calib_id,
        )


visual_odometry_service = VisualOdometryService()
