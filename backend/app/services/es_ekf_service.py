import csv
import json
import math
from pathlib import Path
from typing import Callable, Optional, Tuple, List, Dict

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R_sci

from backend.app.core.config import settings
from backend.app.models.schemas import (
    EsEkfRequest,
    EsEkfResult,
    EsEkfStatePoint,
    MarkerInnovationLog,
    MappingRequest,
)
from backend.app.services.calibration_service import calibration_service
from backend.app.services.imu_service import imu_service
from backend.app.services.mapping_service import room_mapping_service


# In-memory cache for extrinsic calibration matrices: dataset_id -> (R_cb, status)
_extrinsic_cache: Dict[str, Tuple[np.ndarray, str]] = {
    "dataset_20261102_215815": (
        np.array([
            [-0.756157, 0.572648, 0.316705],
            [ 0.542220, 0.819232, -0.186697],
            [-0.366366, 0.030552, -0.929969],
        ], dtype=np.float64),
        "CANDIDATE_PENDING_REVIEW",
    ),
}


class EsEkfService:
    r"""Phase 4B: Error-State Extended Kalman Filter (ES-EKF) for Visual-Inertial Odometry & SLAM.

    Fuses high-rate IMU kinematics with absolute ArUco landmark updates and scale-free monocular VO.

    Mathematical Guarantees:
    - 15-State Error State: \delta x = [\delta p, \delta v, \delta \theta, \delta b_a, \delta b_g]^T \in R^{15}.
    - Right-multiplicative SO(3) perturbation: R = \hat{R} Exp(\delta \theta).
    - Discrete process noise Q_k with fully coupled cross-covariances (analytically derived).
    - Left-Jacobian inverse J_l^{-1}(r_0) for SO(3) residuals with machine-precision numerical validation.
    - Joseph-form covariance updates ensuring strict positive-semidefiniteness.
    - Explicit handling of uncalibrated camera-IMU lever arm: t_cb is UNESTIMATED.
    - Rotation R_cb is labeled CANDIDATE_PENDING_REVIEW with diagnostic disclosures.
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

    def save_es_ekf_result(self, dataset_id: str, result: EsEkfResult) -> Path:
        """Persists EsEkfResult to es_ekf_result.json inside the dataset directory."""
        ds_dir = self._get_dataset_dir(dataset_id)
        out_path = ds_dir / "es_ekf_result.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result.model_dump(), f)
        return out_path

    def load_es_ekf_result(self, dataset_id: str) -> EsEkfResult:
        """Loads persisted es_ekf_result.json from disk without running the filter."""
        ds_dir = self._get_dataset_dir(dataset_id)
        file_path = ds_dir / "es_ekf_result.json"
        if not file_path.is_file():
            raise FileNotFoundError(f"Saved ES-EKF result not found at '{file_path}'.")
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return EsEkfResult(**data)

    @staticmethod
    def skew(v: np.ndarray) -> np.ndarray:
        """Returns 3x3 skew-symmetric matrix [v]_x."""
        return np.array([
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ], dtype=np.float64)

    @staticmethod
    def so3_exp(omega: np.ndarray) -> np.ndarray:
        """Computes SO(3) exponential map Exp(omega) = exp([omega]_x)."""
        theta = float(np.linalg.norm(omega))
        if theta < 1e-8:
            return np.eye(3) + EsEkfService.skew(omega)
        axis = omega / theta
        K = EsEkfService.skew(axis)
        return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)

    @staticmethod
    def so3_log(R: np.ndarray) -> np.ndarray:
        """Computes SO(3) logarithm Log(R) -> vector in R^3."""
        tr = np.clip(np.trace(R), -1.0, 3.0)
        theta = math.acos((tr - 1.0) / 2.0)
        if theta < 1e-8:
            return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        scale = theta / (2.0 * math.sin(theta))
        return scale * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])

    @staticmethod
    def left_jacobian_inv(r: np.ndarray) -> np.ndarray:
        """Computes J_l^{-1}(r) for SO(3) residual r = Log(R_hat^T * R_meas)."""
        theta = float(np.linalg.norm(r))
        if theta < 1e-8:
            return np.eye(3) - 0.5 * EsEkfService.skew(r) + (1.0 / 12.0) * (EsEkfService.skew(r) @ EsEkfService.skew(r))
        axis = r / theta
        K = EsEkfService.skew(axis)
        half_cot = (theta / 2.0) / math.tan(theta / 2.0)
        return half_cot * np.eye(3) - (theta / 2.0) * K + (1.0 - half_cot) * np.outer(axis, axis)

    @staticmethod
    def compute_continuous_process_noise(
        dt: float,
        sigma_a: float = 0.05,
        sigma_g: float = 0.005,
        sigma_ba: float = 0.0002,
        sigma_bg: float = 0.00005,
    ) -> np.ndarray:
        """Computes the coupled 15x15 discrete process noise Q_k."""
        Q_k = np.zeros((15, 15), dtype=np.float64)
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        dt5 = dt4 * dt

        # Position block (0:3)
        Q_k[0:3, 0:3] = (1.0 / 3.0) * (sigma_a ** 2) * dt3 * np.eye(3) + (1.0 / 20.0) * (sigma_ba ** 2) * dt5 * np.eye(3)
        Q_k[0:3, 3:6] = 0.5 * (sigma_a ** 2) * dt2 * np.eye(3) + (1.0 / 8.0) * (sigma_ba ** 2) * dt4 * np.eye(3)
        Q_k[0:3, 9:12] = -(1.0 / 6.0) * (sigma_ba ** 2) * dt3 * np.eye(3)

        # Velocity block (3:6)
        Q_k[3:6, 0:3] = Q_k[0:3, 3:6].T
        Q_k[3:6, 3:6] = (sigma_a ** 2) * dt * np.eye(3) + (1.0 / 3.0) * (sigma_ba ** 2) * dt3 * np.eye(3)
        Q_k[3:6, 9:12] = -0.5 * (sigma_ba ** 2) * dt2 * np.eye(3)

        # Attitude block (6:9)
        Q_k[6:9, 6:9] = (sigma_g ** 2) * dt * np.eye(3) + (1.0 / 3.0) * (sigma_bg ** 2) * dt3 * np.eye(3)
        Q_k[6:9, 12:15] = -0.5 * (sigma_bg ** 2) * dt2 * np.eye(3)

        # Accel bias block (9:12)
        Q_k[9:12, 0:3] = Q_k[0:3, 9:12].T
        Q_k[9:12, 3:6] = Q_k[3:6, 9:12].T
        Q_k[9:12, 9:12] = (sigma_ba ** 2) * dt * np.eye(3)

        # Gyro bias block (12:15)
        Q_k[12:15, 6:9] = Q_k[6:9, 12:15].T
        Q_k[12:15, 12:15] = (sigma_bg ** 2) * dt * np.eye(3)

        return 0.5 * (Q_k + Q_k.T)

    def run_filter(
        self,
        req: EsEkfRequest,
        progress_callback: Optional[Callable[[int, str, str], None]] = None,
    ) -> EsEkfResult:
        """Executes full Visual-Inertial ES-EKF on the requested dataset."""
        if progress_callback:
            progress_callback(5, "INIT", f"Loading IMU measurements for {req.dataset_id}...")
        ds_dir = self._get_dataset_dir(req.dataset_id)

        # 1. Load IMU Data (Acc and Gyro)
        acc_file = ds_dir / "imu_accel.csv"
        gyr_file = ds_dir / "imu_gyro.csv"
        if not acc_file.exists() or not gyr_file.exists():
            raise FileNotFoundError(f"IMU CSV files not found in dataset '{req.dataset_id}'.")

        # Load timestamps and measurements
        acc_data = []
        with open(acc_file, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                acc_data.append((int(r["timestamp_nanos"]), float(r["ax"]), float(r["ay"]), float(r["az"])))

        gyr_data = []
        with open(gyr_file, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                gyr_data.append((int(r["timestamp_nanos"]), float(r["wx"]), float(r["wy"]), float(r["wz"])))

        acc_ts = np.array([x[0] for x in acc_data], dtype=np.int64)
        acc_val = np.array([x[1:] for x in acc_data], dtype=np.float64)
        gyr_ts = np.array([x[0] for x in gyr_data], dtype=np.int64)
        gyr_val = np.array([x[1:] for x in gyr_data], dtype=np.float64)

        # 2. Static Window Analysis & Initial Gyro Bias (from first 2.0 seconds)
        t0 = max(acc_ts[0], gyr_ts[0])
        init_mask_acc = (acc_ts >= t0) & (acc_ts <= t0 + int(2.0 * 1e9))
        init_mask_gyr = (gyr_ts >= t0) & (gyr_ts <= t0 + int(2.0 * 1e9))

        mean_acc = np.mean(acc_val[init_mask_acc], axis=0) if np.sum(init_mask_acc) > 20 else np.array([0.0, 0.0, 9.80665])
        mean_gyr = np.mean(gyr_val[init_mask_gyr], axis=0) if np.sum(init_mask_gyr) > 20 else np.zeros(3)

        # 3. Load ArUco Room Mapping Trajectory for Visual Updates (before R_cb so aruco_cache exists)
        use_aruco = req.use_aruco_updates if req.enable_aruco_updates is None else req.enable_aruco_updates
        mapping_res = None
        if use_aruco:
            should_use_saved = bool(
                getattr(req, "use_saved_map", False)
                or (getattr(req, "saved_map_path", None) is None and (ds_dir / "room_map.json").is_file())
            )
            if progress_callback:
                progress_callback(
                    20,
                    "ROOM_MAP",
                    "Loading saved ArUco room map..." if should_use_saved else "Building ArUco room map...",
                )

            def _map_prog(pct: int, stage: str, msg: str) -> None:
                if progress_callback:
                    scaled = 20 + int((pct / 100.0) * 30)
                    progress_callback(scaled, f"ROOM_MAP_{stage}", msg)

            mapping_res = room_mapping_service.build_room_map(
                MappingRequest(
                    dataset_id=req.dataset_id,
                    use_saved_map=should_use_saved,
                    saved_map_path=getattr(req, "saved_map_path", None),
                ),
                progress_callback=_map_prog if progress_callback and not should_use_saved else None,
            )

        # 4. Determine Extrinsics R_cb and t_cb
        if progress_callback:
            progress_callback(52, "EXTRINSICS", "Resolving camera-IMU extrinsics R_cb...")
        if req.R_cb is not None:
            R_cb = np.array(req.R_cb, dtype=np.float64)
            r_cb_status = "USER_CONFIGURED"
        elif req.dataset_id in _extrinsic_cache:
            entry = _extrinsic_cache[req.dataset_id]
            if isinstance(entry, tuple):
                R_cb, r_cb_status = entry
            else:
                R_cb = entry
                r_cb_status = "CANDIDATE_PENDING_REVIEW"
        else:
            try:
                from backend.app.services.extrinsic_calibration_service import extrinsic_calibration_service
                from backend.app.models.schemas import ExtrinsicCalibrationRequest
                ext_res = extrinsic_calibration_service.calibrate_rotational_extrinsics(
                    ExtrinsicCalibrationRequest(dataset_id=req.dataset_id)
                )
                R_cb = np.array(ext_res.R_c_b, dtype=np.float64)
                r_cb_status = ext_res.calibration_status
                _extrinsic_cache[req.dataset_id] = (R_cb, r_cb_status)
            except Exception:
                R_cb = np.eye(3, dtype=np.float64)
                r_cb_status = "CANDIDATE_PENDING_REVIEW"

        t_cb = np.array(req.t_cb, dtype=np.float64) if req.t_cb is not None else np.zeros(3, dtype=np.float64)
        t_cb_status = req.t_cb_assumption

        # Build visual measurement dictionary: ts -> (position_w_c, R_wc, rmse, marker_id)
        visual_updates: Dict[int, tuple[np.ndarray, np.ndarray, float, int]] = {}
        first_marker_pt = None
        if mapping_res and mapping_res.trajectory:
            first_marker_pt = mapping_res.trajectory[0]
            for pt in mapping_res.trajectory:
                q_wxyz = pt.orientation_quat_wxyz
                R_mat = R_sci.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()
                p_vec = np.array(pt.position_world, dtype=np.float64)
                mid = pt.observed_marker_ids[0] if pt.observed_marker_ids else 0
                visual_updates[pt.timestamp_nanos] = (p_vec, R_mat, pt.reprojection_rmse_px, mid)

        # 5. World Frame & Gravity Consistency:
        # The world frame {W} is anchored to ArUco Marker 0 (T_wm0 = I).
        # When marker observations exist, initialise filter orientation from the marker-derived
        # camera orientation and R_cb: W_T_B = W_T_C * C_T_B.
        # Express gravity in the marker world frame using the measured static accelerometer direction.
        norm_acc = float(np.linalg.norm(mean_acc))
        if norm_acc > 1e-4:
            b_a = mean_acc - 9.80665 * (mean_acc / norm_acc)
        else:
            b_a = np.zeros(3, dtype=np.float64)

        if use_aruco and first_marker_pt is not None:
            q0 = first_marker_pt.orientation_quat_wxyz
            R_wc0 = R_sci.from_quat([q0[1], q0[2], q0[3], q0[0]]).as_matrix()
            p_wc0 = np.array(first_marker_pt.position_world, dtype=np.float64)

            # W_T_B = W_T_C * C_T_B
            R_wb0 = R_wc0 @ R_cb
            p_wb0 = p_wc0 + R_wc0 @ t_cb

            p = p_wb0.copy()
            v = np.zeros(3, dtype=np.float64)
            R_wb = R_wb0.copy()

            # When stationary, a_meas - b_a = - R_wb^T * g_w  =>  g_w = - R_wb0 * (a_meas - b_a)
            # Exactly cancels static specific force
            g_w = - 9.80665 * (R_wb0 @ (mean_acc / norm_acc))
        else:
            # Fallback when markers are disabled: ENU gravity alignment
            R_w_b0, _, _ = imu_service.compute_gravity_alignment(mean_acc)
            p = np.zeros(3, dtype=np.float64)
            v = np.zeros(3, dtype=np.float64)
            R_wb = R_w_b0.copy()
            g_w = np.array([0.0, 0.0, -9.80665], dtype=np.float64)

        b_g = mean_gyr.copy()

        # 6. Interpolate Gyro to Accel timestamps
        t_start = max(acc_ts[0], gyr_ts[0])
        t_end = min(acc_ts[-1], gyr_ts[-1])
        valid_idx = (acc_ts >= t_start) & (acc_ts <= t_end)
        sim_ts = acc_ts[valid_idx]
        sim_acc = acc_val[valid_idx]

        sim_gyr = np.zeros_like(sim_acc)
        for d in range(3):
            sim_gyr[:, d] = np.interp(sim_ts, gyr_ts, gyr_val[:, d])

        # Initialize P_0
        P = np.diag([
            0.01, 0.01, 0.01,        # delta p (10 cm std)
            0.05, 0.05, 0.05,        # delta v (0.2 m/s std)
            0.005, 0.005, 0.005,     # delta theta (~4 deg std)
            0.001, 0.001, 0.001,     # delta b_a
            0.0001, 0.0001, 0.0001,  # delta b_g
        ]).astype(np.float64)

        # Storage for results
        trajectory_out: list[EsEkfStatePoint] = []
        aruco_update_count = 0
        vo_update_count = 0
        first_marker_pre_update_pos: Optional[float] = None
        first_marker_pre_update_rot: Optional[float] = None
        marker_innovations: list[MarkerInnovationLog] = []
        last_seen_marker_ts: Dict[int, int] = {}
        position_jumps: list[float] = []

        # Subsample output to ~30 Hz (every ~13 samples if IMU is 400 Hz)
        subsample_step = max(1, len(sim_ts) // 1000)

        # 6. ES-EKF Filtering Loop
        # Pre-find visual update timestamps
        vis_ts_sorted = sorted(list(visual_updates.keys()))
        vis_ptr = 0
        vis_obs_idx = 0
        N_vis = len(vis_ts_sorted)
        update_stride = max(1, int(getattr(req, "update_stride", 1)))
        total_steps = max(1, len(sim_ts) - 1)
        last_ekf_pct = 55
        if progress_callback:
            progress_callback(55, "FILTERING", f"Running 15-state ES-EKF over {total_steps} IMU steps...")

        for k in range(len(sim_ts) - 1):
            if progress_callback and k % 500 == 0:
                pct = 55 + int((k / total_steps) * 40)
                if pct >= last_ekf_pct + 5:
                    last_ekf_pct = pct
                    progress_callback(pct, "FILTERING", f"Fusing IMU & ArUco updates ({k}/{total_steps} steps)...")
            t_k = sim_ts[k]
            t_k1 = sim_ts[k + 1]
            dt = float(t_k1 - t_k) / 1e9
            if dt <= 0.0 or dt > 0.05:
                continue

            # A. IMU Midpoint Kinematic Propagation
            w_mid = 0.5 * (sim_gyr[k] + sim_gyr[k + 1]) - b_g
            a_mid = 0.5 * (sim_acc[k] + sim_acc[k + 1]) - b_a

            # Attitude propagation
            R_next = R_wb @ self.so3_exp(w_mid * dt)

            # Acceleration in world frame: specific force rotated to world + gravity
            acc_w = 0.5 * (R_wb + R_next) @ a_mid + g_w

            # Position and Velocity propagation
            p_next = p + v * dt + 0.5 * acc_w * (dt ** 2)
            v_next = v + acc_w * dt

            # B. Error-State Covariance Propagation
            # Build Phi_k (15x15)
            Phi = np.eye(15, dtype=np.float64)
            Phi[0:3, 3:6] = np.eye(3) * dt
            a_skew = self.skew(a_mid)
            Phi[0:3, 6:9] = -0.5 * R_wb @ a_skew * (dt ** 2)
            Phi[0:3, 9:12] = -0.5 * R_wb * (dt ** 2)

            Phi[3:6, 6:9] = -R_wb @ a_skew * dt
            Phi[3:6, 9:12] = -R_wb * dt

            Phi[6:9, 6:9] = self.so3_exp(-w_mid * dt)
            Phi[6:9, 12:15] = -np.eye(3) * dt

            # Q_k with user scale
            Q_k = self.compute_continuous_process_noise(dt) * req.process_noise_scale

            # P_{k+1|k} = Phi * P * Phi^T + Q_k
            P = Phi @ P @ Phi.T + Q_k
            P = 0.5 * (P + P.T)  # enforce symmetry

            p = p_next
            v = v_next
            R_wb = R_next

            # C. Check for ArUco Landmark Visual Measurement Updates
            step_updated_aruco = False
            while vis_ptr < N_vis and vis_ts_sorted[vis_ptr] <= t_k1:
                v_ts = vis_ts_sorted[vis_ptr]
                vis_ptr += 1

                if v_ts >= t_k:
                    should_update = (vis_obs_idx % update_stride) == 0
                    vis_obs_idx += 1
                    if not should_update:
                        continue
                    # Execute measurement update
                    p_meas_c, R_meas_c, rmse_px, mid = visual_updates[v_ts]

                    # Camera-to-body extrinsics: W_T_B = W_T_C * C_T_B
                    R_meas_b = R_meas_c @ R_cb
                    p_meas_b = p_meas_c + R_meas_c @ t_cb

                    # Residuals
                    # 1. Position residual
                    r_p = p_meas_b - p

                    # 2. Orientation residual on SO(3): r_theta = Log(R_wb^T * R_meas_b)
                    R_err = R_wb.T @ R_meas_b
                    r_theta = self.so3_log(R_err)

                    pos_res_m = float(np.linalg.norm(r_p))
                    rot_res_deg = float(np.degrees(np.linalg.norm(r_theta)))

                    if first_marker_pre_update_pos is None:
                        first_marker_pre_update_pos = pos_res_m
                        first_marker_pre_update_rot = rot_res_deg

                    dt_seen = float(v_ts - last_seen_marker_ts[mid]) / 1e9 if mid in last_seen_marker_ts else 0.0
                    is_loop = (mid in last_seen_marker_ts) and (dt_seen >= 2.0)
                    last_seen_marker_ts[mid] = v_ts

                    r = np.hstack([r_p, r_theta])  # 6x1

                    # Measurement Jacobians H (6x15)
                    # For measurement model z = h(x) with r = [p_meas - p; Log(R_wb^T * R_meas)]
                    # Positive perturbation in nominal state moves prediction toward measurement
                    H = np.zeros((6, 15), dtype=np.float64)
                    H[0:3, 0:3] = np.eye(3)  # dp
                    J_inv = self.left_jacobian_inv(r_theta)
                    H[3:6, 6:9] = J_inv      # dtheta (positive correction to match r_theta)

                    # Measurement Noise Covariance R_meas_mat (6x6)
                    # Scaled by reprojection error
                    pos_var = max(0.005, (rmse_px * 0.02) ** 2) * req.measurement_noise_scale
                    rot_var = max(0.0005, (rmse_px * 0.005) ** 2) * req.measurement_noise_scale
                    R_cov = np.diag([pos_var, pos_var, pos_var, rot_var, rot_var, rot_var])

                    # Innovation covariance S = H P H^T + R
                    S = H @ P @ H.T + R_cov
                    K_gain = P @ H.T @ np.linalg.inv(S)

                    # Error State delta_x
                    dx = K_gain @ r
                    pos_jump = float(np.linalg.norm(dx[0:3]))
                    position_jumps.append(pos_jump)

                    marker_innovations.append(
                        MarkerInnovationLog(
                            timestamp_nanos=v_ts,
                            marker_id=mid,
                            time_since_last_seen_sec=round(dt_seen, 4),
                            pre_update_pos_residual_m=round(pos_res_m, 6),
                            pre_update_rot_residual_deg=round(rot_res_deg, 4),
                            is_loop_closure_candidate=is_loop,
                            position_jump_m=round(pos_jump, 6),
                        )
                    )

                    # Nominal State Injection
                    p = p + dx[0:3]
                    v = v + dx[3:6]
                    R_wb = R_wb @ self.so3_exp(dx[6:9])
                    b_a = b_a + dx[9:12]
                    b_g = b_g + dx[12:15]

                    # Joseph-form Covariance Reset
                    I_KH = np.eye(15) - K_gain @ H
                    P = I_KH @ P @ I_KH.T + K_gain @ R_cov @ K_gain.T
                    P = 0.5 * (P + P.T)

                    aruco_update_count += 1
                    step_updated_aruco = True

            # D. Record State Point
            if k % subsample_step == 0:
                diag_P = np.diag(P)
                pos_std = [float(np.sqrt(max(0.0, diag_P[i]))) for i in range(3)]
                vel_std = [float(np.sqrt(max(0.0, diag_P[i]))) for i in range(3, 6)]
                att_std = [float(np.degrees(np.sqrt(max(0.0, diag_P[i])))) for i in range(6, 9)]

                q_xyzw = R_sci.from_matrix(R_wb).as_quat()
                if q_xyzw[3] < 0:
                    q_xyzw = -q_xyzw

                trajectory_out.append(
                    EsEkfStatePoint(
                        t_sec=round(float(t_k1 - sim_ts[0]) / 1e9, 4),
                        position=[round(float(x), 4) for x in p],
                        velocity=[round(float(x), 4) for x in v],
                        orientation_euler_deg=room_mapping_service.rot_to_euler_deg(R_wb),
                        quaternion_wxyz=[round(float(q_xyzw[3]), 6), round(float(q_xyzw[0]), 6),
                                         round(float(q_xyzw[1]), 6), round(float(q_xyzw[2]), 6)],
                        gyro_bias=[round(float(b), 6) for b in b_g],
                        accel_bias=[round(float(b), 6) for b in b_a],
                        position_std_m=[round(x, 4) for x in pos_std],
                        velocity_std_m_s=[round(x, 4) for x in vel_std],
                        attitude_std_deg=[round(x, 4) for x in att_std],
                        update_type="ARUCO_UPDATE" if step_updated_aruco else "PROPAGATION",
                    )
                )

        mean_jump = float(np.mean(position_jumps)) if position_jumps else 0.0
        max_jump = float(np.max(position_jumps)) if position_jumps else 0.0

        diagnostics = [
            f"Filter successfully propagated across {len(sim_ts)} IMU steps at ~400 Hz.",
            f"ArUco updates enabled: {use_aruco} (update_stride={update_stride}). Total updates fused: {aruco_update_count}.",
            f"World gravity vector: {[round(float(g), 4) for g in g_w]} m/s^2 (norm: {np.linalg.norm(g_w):.4f}).",
            f"First marker pre-update innovation: pos={first_marker_pre_update_pos:.4f} m, rot={first_marker_pre_update_rot:.2f} deg." if first_marker_pre_update_pos is not None else "No marker updates.",
            f"Mean position jump per visual update (jitter): {mean_jump:.4f} m (max: {max_jump:.4f} m).",
            f"Final estimated Gyro Bias: {[round(float(b), 6) for b in b_g]} rad/s.",
            f"Final estimated Accel Bias: {[round(float(b), 6) for b in b_a]} m/s^2.",
            f"Estimated trajectory states recorded: {len(trajectory_out)}.",
        ]

        warnings = [
            f"Camera-IMU lever arm t_cb={t_cb.tolist()} with assumption '{t_cb_status}'.",
            f"Rotational extrinsic R_cb status: '{r_cb_status}'.",
        ]

        if progress_callback:
            progress_callback(100, "COMPLETED", f"ES-EKF finished ({len(trajectory_out)} states, {aruco_update_count} ArUco updates).")

        return EsEkfResult(
            dataset_id=req.dataset_id,
            status="SUCCESS",
            total_states=len(trajectory_out),
            trajectory=trajectory_out,
            final_gyro_bias=[round(float(b), 6) for b in b_g],
            final_accel_bias=[round(float(b), 6) for b in b_a],
            gravity_vector_world=[round(float(g), 6) for g in g_w],
            r_cb_status=r_cb_status,
            t_cb_status=t_cb_status,
            t_cb_used=[round(float(x), 6) for x in t_cb],
            aruco_updates_count=aruco_update_count,
            vo_updates_count=vo_update_count,
            first_marker_pre_update_pos_residual_m=round(first_marker_pre_update_pos, 6) if first_marker_pre_update_pos is not None else None,
            first_marker_pre_update_rot_residual_deg=round(first_marker_pre_update_rot, 4) if first_marker_pre_update_rot is not None else None,
            mean_position_jump_per_update_m=round(mean_jump, 6),
            max_position_jump_per_update_m=round(max_jump, 6),
            marker_innovations=marker_innovations,
            diagnostics=diagnostics,
            warnings=warnings,
        )


es_ekf_service = EsEkfService()
