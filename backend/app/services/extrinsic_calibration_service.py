import csv
import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.models.schemas import (
    ExtrinsicCalibrationRequest,
    ExtrinsicCalibrationResult,
)
from backend.app.services.calibration_service import calibration_service

_extrinsic_result_cache: dict[tuple, ExtrinsicCalibrationResult] = {}


class ExtrinsicCalibrationService:
    r"""Phase 4A: Physical Camera-IMU Rotational Hand-Eye Calibration Service.

    Solves the rigid-body rotation R_cb between the IMU body frame F_b and camera frame F_c:
        A_k * R_cb = R_cb * B_k
    where:
        A_k = R_c1_c2 = R_c1_m * R_c2_m^T (relative camera rotation from ArUco PnP)
        B_k = R_b1_b2 = \int_{t1}^{t2} Exp(w(t) - b_g) dt (relative body rotation from gyro)

    Mathematical Guarantees:
    - Explicit coordinate frame definitions (OpenCV camera vs Android IMU).
    - Closed-form quaternion SVD solution finding the global SO(3) minimum.
    - True metric PnP camera poses anchored with measured ArUco marker dimensions (100 mm).
    - Independent motion pairs train/test validation split.
    - Strict SO(3) determinant (+1) and orthogonality checks.
    - Zero fabrication: translation is NOT estimated, and nominal angles are NOT substituted.
    """

    def __init__(self, data_dir: Optional[Path] = None):
        self._custom_data_dir = data_dir

        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector_params = cv2.aruco.DetectorParameters()
        self.detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.detector_params)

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

    def _get_active_camera_params(self) -> Tuple[np.ndarray, np.ndarray, str]:
        calib = calibration_service.get_active_calibration()
        if calib is None:
            raise ValueError(
                "No active camera calibration found. Camera calibration matrix K and distortion coefficients D "
                "are strictly required for accurate PnP pose estimation."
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
        """Converts 3x3 rotation matrix to unit quaternion [w, x, y, z] with w >= 0."""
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
        if q[0] < 0:
            q = -q
        return [round(float(x), 6) for x in q]

    @staticmethod
    def rot_to_euler_deg(R: np.ndarray) -> list[float]:
        """Converts 3x3 rotation matrix to Euler angles [Roll, Pitch, Yaw] in degrees (Z-Y-X convention)."""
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

    def calibrate_rotational_extrinsics(
        self, req: ExtrinsicCalibrationRequest
    ) -> ExtrinsicCalibrationResult:
        ds_dir = self._get_dataset_dir(req.dataset_id)
        K, D, calib_id = self._get_active_camera_params()

        # 1. Load Gyroscope Samples
        gyro_file = ds_dir / "imu_gyro.csv"
        if not gyro_file.exists():
            raise FileNotFoundError(f"imu_gyro.csv not found in dataset '{req.dataset_id}'.")

        gyr_ts_list: list[int] = []
        gyr_val_list: list[list[float]] = []
        with open(gyro_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts = int(row.get("timestamp_nanos") or row.get("timestamp_ns") or 0)
                gyr_ts_list.append(ts)
                gyr_val_list.append([
                    float(row["wx"]), float(row["wy"]), float(row["wz"])
                ])

        if len(gyr_ts_list) < 100:
            raise ValueError("Insufficient gyroscope samples for calibration.")

        gyr_ts = np.array(gyr_ts_list, dtype=np.int64)
        gyr_val = np.array(gyr_val_list, dtype=np.float64)

        # 2. Static Gyroscope Bias Estimation (initial 3.0s window)
        t_start = gyr_ts[0]
        static_mask = (gyr_ts >= t_start) & (gyr_ts <= t_start + int(3.0 * 1e9))
        if np.sum(static_mask) >= 50:
            gyro_bias = np.mean(gyr_val[static_mask], axis=0)
        else:
            gyro_bias = np.zeros(3)
        gyr_corr = gyr_val - gyro_bias

        # 3. Load Images & Detect ArUco Marker PnP Poses
        img_csv = ds_dir / "images.csv"
        if not img_csv.exists():
            raise FileNotFoundError(f"images.csv not found in dataset '{req.dataset_id}'.")

        cam_frames: list[tuple[int, int, str]] = []
        with open(img_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                f_idx = int(row["frame_index"])
                ts = int(row.get("timestamp_nanos") or row.get("timestamp_ns") or 0)
                fname = row.get("file_name") or row.get("filename") or ""
                cam_frames.append((f_idx, ts, fname))

        half_l = req.marker_size_m / 2.0
        obj_pts = np.array([
            [-half_l, half_l, 0.0],
            [half_l, half_l, 0.0],
            [half_l, -half_l, 0.0],
            [-half_l, -half_l, 0.0],
        ], dtype=np.float32)

        safe_calib = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in calib_id)
        size_mm = int(round(req.marker_size_m * 1000.0))
        ext_cache_key = (
            req.dataset_id,
            calib_id,
            size_mm,
            round(float(req.min_rotation_deg), 4),
            round(float(req.max_angle_diff_deg), 4),
            round(float(req.train_split_ratio), 4),
            len(cam_frames),
            len(gyr_ts_list),
        )
        if ext_cache_key in _extrinsic_result_cache:
            return _extrinsic_result_cache[ext_cache_key]

        ext_cache_path = ds_dir / f"extrinsic_calib_{safe_calib}_{size_mm}mm.json"
        if ext_cache_path.is_file():
            try:
                with open(ext_cache_path, "r", encoding="utf-8") as ef:
                    epayload = json.load(ef)
                emeta = epayload.get("meta", {})
                if (
                    emeta.get("calib_id") == calib_id
                    and int(emeta.get("size_mm", -1)) == size_mm
                    and abs(float(emeta.get("min_rotation_deg", -1)) - req.min_rotation_deg) < 1e-4
                    and abs(float(emeta.get("max_angle_diff_deg", -1)) - req.max_angle_diff_deg) < 1e-4
                    and abs(float(emeta.get("train_split_ratio", -1)) - req.train_split_ratio) < 1e-4
                    and int(emeta.get("total_frames", -1)) == len(cam_frames)
                    and int(emeta.get("gyro_samples", -1)) == len(gyr_ts_list)
                ):
                    cached_res = ExtrinsicCalibrationResult(**epayload["result"])
                    _extrinsic_result_cache[ext_cache_key] = cached_res
                    return cached_res
            except Exception:
                pass

        pnp_poses: dict[int, tuple[int, np.ndarray]] = {}  # f_idx -> (timestamp, R_cm)
        aruco_cache_path = ds_dir / f"aruco_cache_{safe_calib}_{size_mm}mm.json"
        loaded_from_aruco_cache = False
        if aruco_cache_path.is_file():
            try:
                with open(aruco_cache_path, "r", encoding="utf-8") as af:
                    apayload = json.load(af)
                if (
                    apayload.get("calib_id") == calib_id
                    and abs(float(apayload.get("marker_size_m", 0.0)) - req.marker_size_m) < 1e-6
                    and int(apayload.get("total_frames", -1)) == len(cam_frames)
                ):
                    aframes = apayload.get("frames", {})
                    for f_idx, ts, _ in cam_frames:
                        entries = aframes.get(str(f_idx))
                        if not entries:
                            continue
                        for entry in entries:
                            if int(entry[0]) == 0 and entry[2]:
                                best_cand = min(entry[2], key=lambda c: float(c[2]))
                                R_cm = np.array(best_cand[0], dtype=np.float64).reshape(3, 3)
                                pnp_poses[f_idx] = (ts, R_cm)
                                break
                    loaded_from_aruco_cache = True
            except Exception:
                pnp_poses.clear()

        if not loaded_from_aruco_cache:
            tls = threading.local()

            def _get_thread_detector():
                det = getattr(tls, "detector", None)
                if det is None:
                    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
                    p = cv2.aruco.DetectorParameters()
                    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
                    det = cv2.aruco.ArucoDetector(d, p)
                    tls.detector = det
                return det

            def _detect_marker0(item: tuple[int, int, str]) -> Optional[tuple[int, int, np.ndarray]]:
                f_idx, ts, fname = item
                img_path = ds_dir / fname
                if not img_path.exists():
                    return None
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    return None
                corners, ids, _ = _get_thread_detector().detectMarkers(img)
                if ids is not None and len(ids) > 0 and 0 in ids.flatten():
                    for i, mid in enumerate(ids.flatten()):
                        if mid == 0:
                            c_2d = corners[i][0]
                            succ, rvec, _ = cv2.solvePnP(
                                obj_pts, c_2d.astype(np.float32), K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE
                            )
                            if not succ:
                                succ, rvec, _ = cv2.solvePnP(
                                    obj_pts, c_2d.astype(np.float32), K, D, flags=cv2.SOLVEPNP_ITERATIVE
                                )
                            if succ:
                                R_cm, _ = cv2.Rodrigues(rvec)
                                return (f_idx, ts, R_cm)
                            break
                return None

            workers = min(6, os.cpu_count() or 4)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for res_item in pool.map(_detect_marker0, cam_frames):
                    if res_item is not None:
                        pnp_poses[res_item[0]] = (res_item[1], res_item[2])

        det_frames = sorted(list(pnp_poses.keys()))
        if len(det_frames) < 30:
            return self._build_failure_result(
                req.dataset_id,
                "INSUFFICIENT_VIEWS",
                f"Too few valid ArUco views detected ({len(det_frames)} < 30 required).",
                gyro_bias,
            )

        # 4. Form Relative Motion Pairs (A_k, B_k)
        A_list: list[np.ndarray] = []
        B_list: list[np.ndarray] = []
        angle_diffs: list[float] = []

        for idx_pos in range(len(det_frames)):
            f1 = det_frames[idx_pos]
            t1, R1 = pnp_poses[f1]

            for step in [4, 6, 8]:
                if idx_pos + step >= len(det_frames):
                    continue
                f2 = det_frames[idx_pos + step]
                if (f2 - f1) != step:  # ensure continuity without dropout in-between
                    continue

                t2, R2 = pnp_poses[f2]
                dt = (t2 - t1) / 1e9
                if dt < 0.08 or dt > 0.40:
                    continue

                # Camera relative rotation: R_c1_c2 = R_c1_m * R_c2_m.T
                A = R1 @ R2.T
                theta_A = float(np.linalg.norm(cv2.Rodrigues(A)[0]))
                if math.degrees(theta_A) < req.min_rotation_deg:
                    continue

                # Integrate gyro on SO(3)
                mask = (gyr_ts >= t1) & (gyr_ts <= t2)
                if np.sum(mask) < 8:
                    continue

                g_ts = gyr_ts[mask]
                g_val = gyr_corr[mask]

                R_b1_b2 = np.eye(3)
                for i in range(len(g_ts) - 1):
                    dt_i = float(g_ts[i + 1] - g_ts[i]) / 1e9
                    w_mid = 0.5 * (g_val[i] + g_val[i + 1])
                    norm_w = float(np.linalg.norm(w_mid))
                    if norm_w > 1e-8:
                        axis = w_mid / norm_w
                        dR, _ = cv2.Rodrigues(axis * (norm_w * dt_i))
                        R_b1_b2 = R_b1_b2 @ dR

                B = R_b1_b2
                theta_B = float(np.linalg.norm(cv2.Rodrigues(B)[0]))

                # Check trace/angle consistency
                diff_deg = abs(math.degrees(theta_A - theta_B))
                if diff_deg <= req.max_angle_diff_deg:
                    A_list.append(A)
                    B_list.append(B)
                    angle_diffs.append(diff_deg)

        total_pairs = len(A_list)
        if total_pairs < 20:
            return self._build_failure_result(
                req.dataset_id,
                "INSUFFICIENT_PAIRS",
                f"Only {total_pairs} motion pairs met consistency checks (< 20 required).",
                gyro_bias,
            )

        # 5. Train / Test Split for Independent Validation
        train_ratio = max(0.5, min(req.train_split_ratio, 0.85))
        n_train = max(15, int(train_ratio * total_pairs))
        A_train, B_train = A_list[:n_train], B_list[:n_train]
        A_test, B_test = A_list[n_train:], B_list[n_train:]

        # 6. Solve Closed-Form Quaternion SVD Hand-Eye on Train Set
        M = np.zeros((4, 4), dtype=np.float64)
        for A, B in zip(A_train, B_train):
            q_A = self._rot_to_quat_xyzw(A)
            q_B = self._rot_to_quat_xyzw(B)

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

        U_m, S_m, Vt_m = np.linalg.svd(M)
        q_sol = Vt_m[-1]
        q_sol = q_sol / np.linalg.norm(q_sol)
        if q_sol[3] < 0:
            q_sol = -q_sol

        # Convert quaternion to 3x3 rotation matrix
        R_raw = self._quat_xyzw_to_rot(q_sol)

        # Enforce strict SO(3) via polar projection
        U_r, _, Vt_r = np.linalg.svd(R_raw)
        R_cb = U_r @ Vt_r
        if np.linalg.det(R_cb) < 0:
            R_cb = U_r @ np.diag([1.0, 1.0, -1.0]) @ Vt_r

        det_val = float(np.linalg.det(R_cb))
        ortho_err = float(np.linalg.norm(R_cb.T @ R_cb - np.eye(3)))
        cond_num = float(S_m[-2] / max(S_m[-1], 1e-12))

        # 7. Evaluate Residuals on Train and Test Sets
        train_res = [self._rotation_error_deg(A, B, R_cb) for A, B in zip(A_train, B_train)]
        test_res = [self._rotation_error_deg(A, B, R_cb) for A, B in zip(A_test, B_test)]

        train_rmse = float(np.sqrt(np.mean(np.array(train_res) ** 2)))
        test_rmse = float(np.sqrt(np.mean(np.array(test_res) ** 2))) if test_res else train_rmse

        mean_res = float(np.mean(train_res))
        median_res = float(np.median(train_res))
        max_res = float(np.max(train_res))

        # 8. Strict Validation Gate (requires true 3D excitation with S[-2]/S[-1] >= 1.50)
        is_so3_valid = (abs(det_val - 1.0) < 1e-5) and (ortho_err < 1e-5)
        is_accuracy_valid = (train_rmse < 6.0) and (test_rmse < 8.0)
        is_conditioned = cond_num >= 1.50

        validation_passed = is_so3_valid and is_accuracy_valid and is_conditioned and (len(train_res) >= 15)

        diagnostics: list[str] = [
            f"Closed-form Quaternion SVD Hand-Eye optimization evaluated over {total_pairs} motion pairs.",
            f"Training set: {len(A_train)} pairs (RMSE: {train_rmse:.2f}°), Independent test set: {len(A_test)} pairs (RMSE: {test_rmse:.2f}°).",
            f"Strict SO(3) verified: det(R) = {det_val:.6f}, orthogonality error ||R^T R - I|| = {ortho_err:.2e}.",
            f"Conditioning ratio S[-2]/S[-1] = {cond_num:.2f} (strict 3D excitation threshold >= 1.50).",
        ]
        warnings: list[str] = []

        if not is_conditioned:
            status = "CONDITIONING_INSUFFICIENT"
            calib_status = "CANDIDATE_PENDING_REVIEW"
            warnings.append(
                f"Motion excitation is primarily planar (conditioning ratio S[-2]/S[-1] = {cond_num:.2f} < 1.50). "
                f"R_cb rotation matrix retained as CANDIDATE_PENDING_REVIEW."
            )
        elif not (is_so3_valid and is_accuracy_valid and len(train_res) >= 15):
            status = "VALIDATION_FAILED"
            calib_status = "FAILED_VALIDATION"
            warnings.append(
                f"Extrinsic calibration validation gate failed. Train RMSE ({train_rmse:.2f}°) or Test RMSE ({test_rmse:.2f}°) exceeded threshold."
            )
        else:
            status = "SUCCESS"
            calib_status = "CALIBRATED_VERIFIED"
            diagnostics.append(
                "Physical camera-to-IMU rotation R_cb successfully calibrated and independently verified with 3D excitation."
            )

        q_wxyz = self.rot_to_quaternion(R_cb)
        euler_deg = self.rot_to_euler_deg(R_cb)

        result_obj = ExtrinsicCalibrationResult(
            dataset_id=req.dataset_id,
            status=status,
            calibration_status=calib_status,
            R_c_b=[[round(float(c), 6) for c in row] for row in R_cb],
            quaternion_wxyz=q_wxyz,
            euler_angles_deg=euler_deg,
            determinant=round(det_val, 6),
            orthogonality_error=round(ortho_err, 7),
            total_motion_pairs=total_pairs,
            inliers_count=total_pairs,
            train_pairs_count=len(A_train),
            test_pairs_count=len(A_test),
            mean_residual_deg=round(mean_res, 3),
            median_residual_deg=round(median_res, 3),
            rmse_residual_deg=round(train_rmse, 3),
            max_residual_deg=round(max_res, 3),
            test_rmse_residual_deg=round(test_rmse, 3),
            condition_number=round(cond_num, 3),
            gyro_bias_used=[round(float(b), 6) for b in gyro_bias],
            validation_passed=validation_passed,
            diagnostics=diagnostics,
            warnings=warnings,
        )
        _extrinsic_result_cache[ext_cache_key] = result_obj
        try:
            with open(ext_cache_path, "w", encoding="utf-8") as ef:
                json.dump(
                    {
                        "meta": {
                            "calib_id": calib_id,
                            "size_mm": size_mm,
                            "min_rotation_deg": float(req.min_rotation_deg),
                            "max_angle_diff_deg": float(req.max_angle_diff_deg),
                            "train_split_ratio": float(req.train_split_ratio),
                            "total_frames": len(cam_frames),
                            "gyro_samples": len(gyr_ts_list),
                        },
                        "result": result_obj.model_dump(),
                    },
                    ef,
                )
        except Exception:
            pass
        return result_obj

    def _build_failure_result(
        self, dataset_id: str, status: str, error_msg: str, gyro_bias: np.ndarray
    ) -> ExtrinsicCalibrationResult:
        return ExtrinsicCalibrationResult(
            dataset_id=dataset_id,
            status=status,
            calibration_status="FAILED_VALIDATION",
            R_c_b=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
            euler_angles_deg=[0.0, 0.0, 0.0],
            determinant=1.0,
            orthogonality_error=0.0,
            total_motion_pairs=0,
            inliers_count=0,
            train_pairs_count=0,
            test_pairs_count=0,
            mean_residual_deg=0.0,
            median_residual_deg=0.0,
            rmse_residual_deg=0.0,
            max_residual_deg=0.0,
            test_rmse_residual_deg=0.0,
            condition_number=0.0,
            gyro_bias_used=[round(float(b), 6) for b in gyro_bias],
            validation_passed=False,
            diagnostics=[],
            warnings=[error_msg],
        )

    @staticmethod
    def _rotation_error_deg(A: np.ndarray, B: np.ndarray, R_cb: np.ndarray) -> float:
        """Computes geodesic rotation error in degrees: ||Log(A * R_cb * B^T * R_cb^T)||."""
        err_mat = A @ R_cb @ B.T @ R_cb.T
        rvec, _ = cv2.Rodrigues(err_mat)
        return float(np.degrees(np.linalg.norm(rvec)))

    @staticmethod
    def _rot_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
        """Converts 3x3 rotation matrix to quaternion [x, y, z, w] with w >= 0."""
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

        q = np.array([qx, qy, qz, qw], dtype=np.float64)
        q = q / max(np.linalg.norm(q), 1e-12)
        if q[3] < 0:
            q = -q
        return q

    @staticmethod
    def _quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
        """Converts quaternion [x, y, z, w] to 3x3 rotation matrix."""
        x, y, z, w = q
        return np.array([
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ], dtype=np.float64)


extrinsic_calibration_service = ExtrinsicCalibrationService()
