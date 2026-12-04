import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.models.schemas import (
    ArUcoMarkerDetection,
    KltFeatureTrack,
    FramePerceptionResult,
)
from backend.app.services.calibration_service import calibration_service


class VisionService:
    def __init__(self):
        # Initialize modern OpenCV ArUco detector (OpenCV 4.7+ / 5.x)
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector_params = cv2.aruco.DetectorParameters()
        self.detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.detector_params)

    def detect_aruco_markers(
        self,
        image: np.ndarray,
        marker_size_m: Optional[float] = None,
        camera_matrix: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
    ) -> list[ArUcoMarkerDetection]:
        """Detects DICT_4X4_50 ArUco markers and estimates 6-DoF pose if calibrated.
        
        CRITICAL: Never assumes default physical marker size.
        If marker_size_m is not explicitly provided, returns 2D corners and IDs
        with scale_status='UNSCALED_NO_CALIBRATION' and pose=None.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        corners, ids, rejected = self.detector.detectMarkers(gray)

        results: list[ArUcoMarkerDetection] = []
        if ids is None or len(corners) == 0:
            return results

        can_solve_pose = (
            marker_size_m is not None
            and marker_size_m > 0.0
            and camera_matrix is not None
            and dist_coeffs is not None
        )

        # 3D model coordinates of marker corners in marker frame {M}: center at origin, Z=0
        if can_solve_pose:
            half_l = marker_size_m / 2.0
            obj_pts = np.array([
                [-half_l, half_l, 0.0],
                [half_l, half_l, 0.0],
                [half_l, -half_l, 0.0],
                [-half_l, -half_l, 0.0],
            ], dtype=np.float32)

        for i in range(len(ids)):
            marker_id = int(ids[i][0]) if hasattr(ids[i], "__len__") else int(ids[i])
            c_2d = corners[i][0]  # Shape: (4, 2)
            corners_list = [[float(pt[0]), float(pt[1])] for pt in c_2d]

            rvec_list: Optional[list[float]] = None
            tvec_list: Optional[list[float]] = None
            dist_m: Optional[float] = None
            residual_px: Optional[float] = None
            scale_status = "UNSCALED_NO_CALIBRATION"

            if can_solve_pose:
                success, rvec, tvec = cv2.solvePnP(
                    obj_pts,
                    c_2d.astype(np.float32),
                    camera_matrix,
                    dist_coeffs,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE
                )
                if not success:
                    # Fallback to standard iterative Levenberg-Marquardt
                    success, rvec, tvec = cv2.solvePnP(
                        obj_pts,
                        c_2d.astype(np.float32),
                        camera_matrix,
                        dist_coeffs,
                        flags=cv2.SOLVEPNP_ITERATIVE
                    )

                if success:
                    rvec_list = [float(r) for r in rvec.flatten()]
                    tvec_list = [float(t) for t in tvec.flatten()]
                    dist_m = float(np.linalg.norm(tvec))
                    scale_status = "METRIC_ANCHORED"

                    # Compute reprojection residual
                    proj_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, camera_matrix, dist_coeffs)
                    residual_px = float(np.mean(np.linalg.norm(c_2d - proj_pts.reshape(-1, 2), axis=1)))

            results.append(
                ArUcoMarkerDetection(
                    marker_id=marker_id,
                    corners_2d=corners_list,
                    rvec=rvec_list,
                    tvec=tvec_list,
                    distance_meters=dist_m,
                    reprojection_residual_pixels=residual_px,
                    scale_status=scale_status,
                )
            )

        return results

    def track_klt_features(
        self,
        prev_image: np.ndarray,
        curr_image: np.ndarray,
        max_features: int = 150,
    ) -> list[KltFeatureTrack]:
        """Tracks Shi-Tomasi corners between consecutive frames via Pyramidal Lucas-Kanade.
        
        Uses forward-backward tracking consistency to eliminate spurious matches.
        Scale note: Monocular optical flow motion is strictly unscaled pixel displacement (UNSCALED_RELATIVE).
        """
        prev_gray = cv2.cvtColor(prev_image, cv2.COLOR_BGR2GRAY) if len(prev_image.shape) == 3 else prev_image
        curr_gray = cv2.cvtColor(curr_image, cv2.COLOR_BGR2GRAY) if len(curr_image.shape) == 3 else curr_image

        # 1. Detect strong corners in previous frame
        pts_prev = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=max_features,
            qualityLevel=0.01,
            minDistance=12.0,
            blockSize=7,
        )

        if pts_prev is None or len(pts_prev) == 0:
            return []

        # 2. Forward tracking: prev -> curr
        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        pts_curr, status_fwd, err_fwd = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts_prev, None, **lk_params)

        # 3. Backward tracking: curr -> prev (consistency check)
        pts_back, status_back, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, pts_curr, None, **lk_params)

        # 4. Filter inliers
        tracks: list[KltFeatureTrack] = []
        if pts_curr is None or pts_back is None:
            return tracks

        fb_diff = np.linalg.norm(pts_prev - pts_back, axis=2).flatten()

        track_id = 0
        for i in range(len(pts_prev)):
            if status_fwd[i][0] == 1 and status_back[i][0] == 1 and fb_diff[i] < 1.0:
                p0 = pts_prev[i][0]
                p1 = pts_curr[i][0]
                dx = float(p1[0] - p0[0])
                dy = float(p1[1] - p0[1])
                conf = float(max(0.0, 1.0 - (fb_diff[i] / 1.0)))

                tracks.append(
                    KltFeatureTrack(
                        feature_id=track_id,
                        pixel_coordinate=[float(p1[0]), float(p1[1])],
                        motion_vector=[dx, dy],
                        tracking_confidence=round(conf, 3),
                        track_age_frames=1,
                    )
                )
                track_id += 1

        return tracks

    def process_frame(
        self,
        dataset_id: str,
        frame_index: int,
        marker_size_m: Optional[float] = None,
    ) -> FramePerceptionResult:
        """Processes a single frame in the dataset: ArUco markers + KLT motion from prior frame."""
        t_start = time.perf_counter()

        frames_dir = settings.EXTRACTED_DIR / dataset_id / "frames"
        if not frames_dir.exists() and (settings.EXTRACTED_DIR / dataset_id / "images").exists():
            frames_dir = settings.EXTRACTED_DIR / dataset_id / "images"

        frame_files = sorted([
            p for p in frames_dir.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])

        if frame_index < 0 or frame_index >= len(frame_files):
            raise IndexError(f"Frame index {frame_index} out of bounds (total frames: {len(frame_files)}).")

        curr_img = cv2.imread(str(frame_files[frame_index]))
        if curr_img is None:
            raise ValueError(f"Could not read frame file: {frame_files[frame_index].name}")

        h, w = curr_img.shape[:2]

        # Load active calibration if available
        calib = calibration_service.get_active_calibration()
        K_np: Optional[np.ndarray] = None
        D_np: Optional[np.ndarray] = None
        if calib is not None:
            K_np = np.array([
                [calib.camera_matrix.fx, 0.0, calib.camera_matrix.cx],
                [0.0, calib.camera_matrix.fy, calib.camera_matrix.cy],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            D_np = np.array([
                calib.distortion_coefficients.k1,
                calib.distortion_coefficients.k2,
                calib.distortion_coefficients.p1,
                calib.distortion_coefficients.p2,
                calib.distortion_coefficients.k3,
            ], dtype=np.float64)

        # 1. ArUco detection
        markers = self.detect_aruco_markers(
            curr_img,
            marker_size_m=marker_size_m,
            camera_matrix=K_np,
            dist_coeffs=D_np,
        )

        # 2. KLT feature tracking from previous frame if available
        feature_tracks: list[KltFeatureTrack] = []
        if frame_index > 0:
            prev_img = cv2.imread(str(frame_files[frame_index - 1]))
            if prev_img is not None:
                feature_tracks = self.track_klt_features(prev_img, curr_img)

        # Retrieve frame timestamp from images.csv if present
        timestamp_ns = 0
        csv_file = settings.EXTRACTED_DIR / dataset_id / "images.csv"
        if csv_file.exists():
            try:
                import csv
                with open(csv_file, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for i, row in enumerate(reader):
                        if i == frame_index:
                            timestamp_ns = int(row.get("timestamp_nanos") or row.get("timestamp_ns") or 0)
                            break
            except Exception:
                pass

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        return FramePerceptionResult(
            dataset_id=dataset_id,
            frame_index=frame_index,
            timestamp_nanos=timestamp_ns,
            resolution=[w, h],
            markers_detected=markers,
            feature_tracks_count=len(feature_tracks),
            feature_tracks=feature_tracks,
            visual_odometry_scale_status="UNSCALED_RELATIVE",
            processing_time_ms=round(elapsed_ms, 2),
        )

    def generate_annotated_frame(
        self,
        dataset_id: str,
        frame_index: int,
        marker_size_m: Optional[float] = None,
        draw_features: bool = True,
        draw_markers: bool = True,
    ) -> np.ndarray:
        """Draws visual perception overlays onto the requested frame."""
        frames_dir = settings.EXTRACTED_DIR / dataset_id / "frames"
        if not frames_dir.exists() and (settings.EXTRACTED_DIR / dataset_id / "images").exists():
            frames_dir = settings.EXTRACTED_DIR / dataset_id / "images"

        frame_files = sorted([
            p for p in frames_dir.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])

        if frame_index < 0 or frame_index >= len(frame_files):
            raise IndexError("Frame index out of bounds")

        img = cv2.imread(str(frame_files[frame_index]))
        if img is None:
            raise ValueError("Frame unreadable")

        annotated = img.copy()

        # Run perception
        perception = self.process_frame(dataset_id, frame_index, marker_size_m=marker_size_m)

        # 1. Draw KLT Optical Flow Tracks
        if draw_features and len(perception.feature_tracks) > 0:
            for track in perception.feature_tracks:
                x1, y1 = int(track.pixel_coordinate[0]), int(track.pixel_coordinate[1])
                dx, dy = track.motion_vector
                x0, y0 = int(x1 - dx), int(y1 - dy)

                cv2.circle(annotated, (x1, y1), 3, (0, 255, 255), -1)  # Yellow point
                cv2.line(annotated, (x0, y0), (x1, y1), (0, 200, 255), 1, cv2.LINE_AA)

        # 2. Draw ArUco Markers & Coordinate Axes
        if draw_markers and len(perception.markers_detected) > 0:
            calib = calibration_service.get_active_calibration()
            K_np = np.array([
                [calib.camera_matrix.fx, 0.0, calib.camera_matrix.cx],
                [0.0, calib.camera_matrix.fy, calib.camera_matrix.cy],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64) if calib else None
            D_np = np.array([
                calib.distortion_coefficients.k1,
                calib.distortion_coefficients.k2,
                calib.distortion_coefficients.p1,
                calib.distortion_coefficients.p2,
                calib.distortion_coefficients.k3,
            ], dtype=np.float64) if calib else None

            for marker in perception.markers_detected:
                pts = np.array(marker.corners_2d, dtype=np.int32)
                cv2.polylines(annotated, [pts], isClosed=True, color=(0, 255, 0), thickness=3)

                # Draw ID tag
                cx = int(np.mean(pts[:, 0]))
                cy = int(np.mean(pts[:, 1]))
                tag_text = f"ID:{marker.marker_id}"
                if marker.distance_meters is not None:
                    tag_text += f" ({marker.distance_meters:.2f}m)"

                cv2.putText(
                    annotated, tag_text, (cx - 30, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA
                )

                # Draw 3D axes if calibrated pose exists
                if marker.rvec is not None and marker.tvec is not None and K_np is not None:
                    axis_length = (marker_size_m or 0.1) * 0.75
                    cv2.drawFrameAxes(
                        annotated,
                        K_np,
                        D_np,
                        np.array(marker.rvec),
                        np.array(marker.tvec),
                        axis_length,
                        thickness=3
                    )

        # Draw HUD badge with scale status
        badge_text = f"Frame {frame_index} | Markers: {len(perception.markers_detected)} | Features: {len(perception.feature_tracks)} | VO: {perception.visual_odometry_scale_status}"
        cv2.rectangle(annotated, (10, 10), (750, 45), (15, 23, 42), -1)
        cv2.rectangle(annotated, (10, 10), (750, 45), (51, 65, 85), 1)
        cv2.putText(annotated, badge_text, (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (226, 232, 240), 1, cv2.LINE_AA)

        return annotated


vision_service = VisionService()
