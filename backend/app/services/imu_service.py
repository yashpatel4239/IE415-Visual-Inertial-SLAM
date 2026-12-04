import csv
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from backend.app.core.config import settings
from backend.app.models.schemas import (
    DeadReckoningRequest,
    DeadReckoningResult,
    ImuAnalysisResponse,
    ImuDiagnostics,
    ImuSamplePoint,
    PreintegrationRequest,
    PreintegrationResult,
    SensorBiasEstimate,
    StateEstimatePoint,
)


class ImuService:
    """Core IMU State Estimation and Kinematics Service for Phase 3A.

    COORDINATE FRAME CONVENTIONS:
    - Body Frame (B): Standard Android device frame
        +X: points right across the screen in portrait orientation.
        +Y: points up along the screen in portrait orientation.
        +Z: points outwards towards the user.
        Accelerometer reports specific force f_b = a_kinematic - R_wb^T * g_w.
        When resting flat face-up on a table, f_b ≈ [0, 0, +9.81] m/s^2.
    - World Frame (W): Local Level Navigation Frame (East-North-Up / ENU)
        +X: Local horizontal X
        +Y: Local horizontal Y
        +Z: Locally UP (anti-parallel to gravity vector)
        Gravity vector in World Frame: g_w = [0, 0, -9.80665] m/s^2.

    SCIENTIFIC NOTE ON INERTIAL DRIFT:
    Unconstrained dead-reckoning from consumer MEMS IMU sensors accumulates drift
    super-linearly (quadratic in velocity, cubic in position) due to residual biases,
    sensor noise, and unmodeled thermal effects. This module provides mathematically
    rigorous baseline integration and on-manifold preintegration for subsequent
    visual-inertial fusion (Phase 4), and does not claim absolute positional ground truth.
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

    def load_imu_raw(self, dataset_id: str) -> Tuple[np.ndarray, np.ndarray, list[dict]]:
        """Loads accel, gyro and image metadata from CSV files.

        Returns:
            acc_data: (N_acc, 4) array of [timestamp_nanos, ax, ay, az]
            gyr_data: (N_gyr, 4) array of [timestamp_nanos, wx, wy, wz]
            images: list of dicts with frame_index, timestamp_nanos, file_name, exposure_time_nanos
        """
        ds_dir = self._get_dataset_dir(dataset_id)
        acc_file = ds_dir / "imu_accel.csv"
        gyr_file = ds_dir / "imu_gyro.csv"
        img_file = ds_dir / "images.csv"

        if not acc_file.exists():
            raise FileNotFoundError(f"Missing 'imu_accel.csv' in dataset {dataset_id}")
        if not gyr_file.exists():
            raise FileNotFoundError(f"Missing 'imu_gyro.csv' in dataset {dataset_id}")

        def read_numeric_csv(file_path: Path) -> np.ndarray:
            with open(file_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                rows = []
                for r in reader:
                    if r and len(r) >= 4:
                        try:
                            rows.append([float(x) for x in r[:4]])
                        except ValueError:
                            continue
            if not rows:
                raise ValueError(f"No valid data samples found in {file_path.name}")
            return np.array(rows, dtype=np.float64)

        acc_data = read_numeric_csv(acc_file)
        gyr_data = read_numeric_csv(gyr_file)

        images = []
        if img_file.exists():
            with open(img_file, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                for r in reader:
                    if r and len(r) >= 2:
                        try:
                            images.append({
                                "frame_index": int(r[0]),
                                "timestamp_nanos": int(float(r[1])),
                                "file_name": r[2] if len(r) > 2 else f"frames/frame_{int(r[0]):06d}.jpg",
                                "exposure_time_nanos": int(float(r[3])) if len(r) > 3 else 0,
                            })
                        except (ValueError, IndexError):
                            continue

        return acc_data, gyr_data, images

    def _compute_diagnostics(self, arr: np.ndarray) -> ImuDiagnostics:
        """Computes statistical diagnostics, sampling jitter, and detects timestamp anomalies."""
        ts = arr[:, 0]
        n_samples = len(arr)
        if n_samples < 2:
            return ImuDiagnostics(
                sample_count=n_samples,
                duration_seconds=0.0,
                mean_sampling_rate_hz=0.0,
                dt_min_ms=0.0,
                dt_max_ms=0.0,
                dt_median_ms=0.0,
                timestamp_jitter_std_ms=0.0,
                duplicate_timestamps_count=0,
                non_monotonic_timestamps_count=0,
                timestamp_gaps_count=0,
                has_nan_or_inf=bool(np.isnan(arr).any() or np.isinf(arr).any()),
            )

        diffs_ns = np.diff(ts)
        diffs_ms = diffs_ns / 1e6
        duration_s = (ts[-1] - ts[0]) / 1e9

        _, counts = np.unique(ts, return_counts=True)
        duplicates = int(np.sum(counts > 1))
        non_monotonic = int(np.sum(diffs_ns <= 0))

        mean_dt_ms = float(np.mean(diffs_ms))
        mean_rate = (1000.0 / mean_dt_ms) if mean_dt_ms > 0 else 0.0

        # Timestamp gaps defined as interval > 3x the median interval
        median_dt_ms = float(np.median(diffs_ms))
        gap_threshold = max(10.0, 3.0 * median_dt_ms)
        gaps_count = int(np.sum(diffs_ms > gap_threshold))

        return ImuDiagnostics(
            sample_count=n_samples,
            duration_seconds=round(duration_s, 4),
            mean_sampling_rate_hz=round(mean_rate, 2),
            dt_min_ms=round(float(np.min(diffs_ms)), 4),
            dt_max_ms=round(float(np.max(diffs_ms)), 4),
            dt_median_ms=round(median_dt_ms, 4),
            timestamp_jitter_std_ms=round(float(np.std(diffs_ms)), 4),
            duplicate_timestamps_count=duplicates,
            non_monotonic_timestamps_count=non_monotonic,
            timestamp_gaps_count=gaps_count,
            has_nan_or_inf=bool(np.isnan(arr).any() or np.isinf(arr).any()),
        )

    @staticmethod
    def so3_exp(theta: np.ndarray) -> np.ndarray:
        """Matrix exponential from so(3) Lie algebra vector to SO(3) rotation matrix (Rodrigues)."""
        angle = float(np.linalg.norm(theta))
        if angle < 1e-10:
            return np.eye(3) + np.array([
                [0.0, -theta[2], theta[1]],
                [theta[2], 0.0, -theta[0]],
                [-theta[1], theta[0], 0.0],
            ])
        axis = theta / angle
        K = np.array([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ])
        return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)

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
        q = q / np.linalg.norm(q)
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

    @classmethod
    def compute_gravity_alignment(cls, acc_static_mean: np.ndarray) -> Tuple[np.ndarray, list[float], list[float]]:
        """Calculates initial attitude rotation matrix R_w_b0 aligning body gravity to World +Z (ENU)."""
        norm_a = float(np.linalg.norm(acc_static_mean))
        if norm_a < 1e-4:
            R_init = np.eye(3)
        else:
            v_from = acc_static_mean / norm_a
            v_to = np.array([0.0, 0.0, 1.0])
            v = np.cross(v_from, v_to)
            c = float(np.dot(v_from, v_to))
            s = float(np.linalg.norm(v))

            if s < 1e-8:
                R_init = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
            else:
                vx = np.array([
                    [0.0, -v[2], v[1]],
                    [v[2], 0.0, -v[0]],
                    [-v[1], v[0], 0.0],
                ])
                R_init = np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s ** 2))

        euler = cls.rot_to_euler_deg(R_init)
        quat = cls.rot_to_quaternion(R_init)
        return R_init, euler, quat

    def analyze_imu(self, dataset_id: str, static_window_duration: float = 1.0) -> ImuAnalysisResponse:
        """Performs comprehensive IMU analysis, bias estimation, and downsampled signal preparation."""
        acc_data, gyr_data, _ = self.load_imu_raw(dataset_id)

        diag_acc = self._compute_diagnostics(acc_data)
        diag_gyr = self._compute_diagnostics(gyr_data)

        t0_acc = acc_data[0, 0]
        t0_gyr = gyr_data[0, 0]
        t0 = min(t0_acc, t0_gyr)
        t_sec_acc = (acc_data[:, 0] - t0) / 1e9
        t_sec_gyr = (gyr_data[:, 0] - t0) / 1e9
        acc = acc_data[:, 1:4]
        gyr = gyr_data[:, 1:4]

        # Static window extraction for bias & gravity alignment using separate masks
        dur = max(0.5, static_window_duration)
        static_mask_acc = t_sec_acc <= dur
        if not np.any(static_mask_acc):
            static_mask_acc = np.ones(min(len(t_sec_acc), 200), dtype=bool)

        static_mask_gyr = t_sec_gyr <= dur
        if not np.any(static_mask_gyr):
            static_mask_gyr = np.ones(min(len(t_sec_gyr), 200), dtype=bool)

        static_acc = acc[static_mask_acc]
        static_gyr = gyr[static_mask_gyr]

        bg_mean = np.mean(static_gyr, axis=0)
        bg_std = np.std(static_gyr, axis=0)

        acc_mean = np.mean(static_acc, axis=0)
        acc_norm = float(np.linalg.norm(acc_mean))

        nominal_g = 9.80665
        residual_g = acc_norm - nominal_g

        bias_est = SensorBiasEstimate(
            static_window_duration_seconds=round(float(np.max(t_sec_acc[static_mask_acc])), 3),
            static_sample_count=int(np.sum(static_mask_acc)),
            measured_gyro_bias_rad_s=[round(float(x), 6) for x in bg_mean],
            gyro_bias_std_rad_s=[round(float(x), 6) for x in bg_std],
            measured_accel_norm_m_s2=round(acc_norm, 4),
            nominal_gravity_m_s2=nominal_g,
            accel_norm_residual_m_s2=round(residual_g, 4),
            assumed_accel_bias_m_s2=[0.0, 0.0, 0.0],
            bias_status="MEASURED_FROM_STATIC_WINDOW",
        )

        _, init_euler, init_quat = self.compute_gravity_alignment(acc_mean)

        # Downsample signals for frontend visualization (approx 200 points)
        step_acc = max(1, len(acc_data) // 200)
        sub_acc = [
            ImuSamplePoint(t_sec=round(float(t_sec_acc[i]), 3), val=[round(float(x), 3) for x in acc[i]])
            for i in range(0, len(acc_data), step_acc)
        ]
        step_gyr = max(1, len(gyr_data) // 200)
        sub_gyr = [
            ImuSamplePoint(t_sec=round(float(t_sec_gyr[i]), 3), val=[round(float(x), 4) for x in gyr[i]])
            for i in range(0, len(gyr_data), step_gyr)
        ]

        return ImuAnalysisResponse(
            dataset_id=dataset_id,
            diagnostics_accel=diag_acc,
            diagnostics_gyro=diag_gyr,
            bias_estimate=bias_est,
            subsampled_accel=sub_acc,
            subsampled_gyro=sub_gyr,
            initial_attitude_euler_deg=init_euler,
            initial_quaternion_wxyz=init_quat,
            coordinate_convention="BODY_ANDROID_XYZ_TO_WORLD_ENU_Z_UP",
            gravity_vector_world=[0.0, 0.0, -nominal_g],
        )

    def preintegrate(self, req: PreintegrationRequest) -> PreintegrationResult:
        """Computes on-manifold IMU preintegration (Forster et al.) between selected keyframe indices."""
        acc_data, gyr_data, images = self.load_imu_raw(req.dataset_id)

        if not images:
            raise ValueError(f"Dataset '{req.dataset_id}' contains no image frame entries in images.csv.")

        i_start = max(0, min(req.start_frame_index, len(images) - 1))
        i_end = max(0, min(req.end_frame_index, len(images) - 1))
        if i_start >= i_end:
            raise ValueError(f"Start frame index ({i_start}) must be strictly less than end frame index ({i_end}).")

        t_start_ns = images[i_start]["timestamp_nanos"]
        t_end_ns = images[i_end]["timestamp_nanos"]

        # Extract overlapping IMU samples
        # Interpolate gyroscope data onto accelerometer timestamps for temporal alignment
        gyr_interp = np.zeros((len(acc_data), 3), dtype=np.float64)
        for c in range(3):
            gyr_interp[:, c] = np.interp(acc_data[:, 0], gyr_data[:, 0], gyr_data[:, c + 1])

        ts_imu = acc_data[:, 0]
        mask = (ts_imu >= t_start_ns) & (ts_imu <= t_end_ns)
        # If camera starts earlier than IMU, clamp to available IMU window
        if not np.any(mask):
            mask = (ts_imu >= ts_imu[0]) & (ts_imu <= min(t_end_ns, ts_imu[-1]))

        acc_slice = acc_data[mask]
        gyr_slice = gyr_interp[mask]

        if len(acc_slice) < 2:
            raise ValueError(f"Insufficient IMU samples ({len(acc_slice)}) between frame {i_start} and {i_end}.")

        # Determine biases
        if req.custom_gyro_bias is not None and len(req.custom_gyro_bias) == 3:
            bg = np.array(req.custom_gyro_bias, dtype=np.float64)
        else:
            # Estimate from initial static slice if available
            t0 = acc_data[0, 0]
            static_mask = (acc_data[:, 0] - t0) / 1e9 <= 1.0
            bg = np.mean(gyr_interp[static_mask], axis=0) if np.any(static_mask) else np.zeros(3)

        if req.custom_accel_bias is not None and len(req.custom_accel_bias) == 3:
            ba = np.array(req.custom_accel_bias, dtype=np.float64)
        else:
            ba = np.zeros(3)

        t_sec = (acc_slice[:, 0] - acc_slice[0, 0]) / 1e9
        acc = acc_slice[:, 1:4]
        gyr = gyr_slice

        # On-manifold preintegration
        delta_R = np.eye(3)
        delta_v = np.zeros(3)
        delta_p = np.zeros(3)

        for k in range(len(t_sec) - 1):
            dt = t_sec[k + 1] - t_sec[k]
            if dt <= 0:
                continue

            w_mid = 0.5 * ((gyr[k] - bg) + (gyr[k + 1] - bg))
            f_mid = 0.5 * ((acc[k] - ba) + (acc[k + 1] - ba))

            dR = self.so3_exp(w_mid * dt)
            delta_p += delta_v * dt + 0.5 * (delta_R @ f_mid) * (dt ** 2)
            delta_v += (delta_R @ f_mid) * dt
            delta_R = delta_R @ dR

        quat = self.rot_to_quaternion(delta_R)
        euler = self.rot_to_euler_deg(delta_R)

        dt_total = (acc_slice[-1, 0] - acc_slice[0, 0]) / 1e9

        return PreintegrationResult(
            dataset_id=req.dataset_id,
            start_frame_index=i_start,
            end_frame_index=i_end,
            start_timestamp_nanos=int(acc_slice[0, 0]),
            end_timestamp_nanos=int(acc_slice[-1, 0]),
            dt_seconds=round(dt_total, 4),
            imu_sample_count=len(acc_slice),
            delta_rotation_quaternion_wxyz=quat,
            delta_rotation_euler_deg=euler,
            delta_velocity_m_s=[round(float(x), 4) for x in delta_v],
            delta_position_meters=[round(float(x), 4) for x in delta_p],
            gyro_bias_used=[round(float(x), 6) for x in bg],
            accel_bias_used=[round(float(x), 6) for x in ba],
        )

    def dead_reckon(self, req: DeadReckoningRequest) -> DeadReckoningResult:
        """Executes full-sequence IMU dead reckoning with gravity compensation and bias removal."""
        acc_data, gyr_data, _ = self.load_imu_raw(req.dataset_id)

        # Interpolate gyroscope measurements onto accelerometer timestamps for unified integration
        N = len(acc_data)
        gyr_aligned = np.zeros((N, 3), dtype=np.float64)
        for c in range(3):
            gyr_aligned[:, c] = np.interp(acc_data[:, 0], gyr_data[:, 0], gyr_data[:, c + 1])

        t0 = acc_data[0, 0]
        t_sec = (acc_data[:, 0] - t0) / 1e9
        acc = acc_data[:, 1:4]
        gyr = gyr_aligned

        # 1. Estimate initial bias & gravity alignment
        static_mask = t_sec <= max(0.5, req.static_window_duration)
        if not np.any(static_mask):
            static_mask = np.ones(min(N, 200), dtype=bool)

        acc_static_mean = np.mean(acc[static_mask], axis=0)
        acc_norm = float(np.linalg.norm(acc_static_mean))
        bg_mean = np.mean(gyr[static_mask], axis=0)

        bg = bg_mean if req.use_measured_bias else np.zeros(3)
        ba = np.zeros(3)

        bias_used = SensorBiasEstimate(
            static_window_duration_seconds=round(float(np.max(t_sec[static_mask])), 3),
            static_sample_count=int(np.sum(static_mask)),
            measured_gyro_bias_rad_s=[round(float(x), 6) for x in bg_mean],
            gyro_bias_std_rad_s=[round(float(x), 6) for x in np.std(gyr[static_mask], axis=0)],
            measured_accel_norm_m_s2=round(acc_norm, 4),
            nominal_gravity_m_s2=9.80665,
            accel_norm_residual_m_s2=round(acc_norm - 9.80665, 4),
            assumed_accel_bias_m_s2=[0.0, 0.0, 0.0],
            bias_status="MEASURED_FROM_STATIC_WINDOW" if req.use_measured_bias else "ZERO_ASSUMED",
        )

        if req.use_gravity_alignment:
            R_w_b0, _, _ = self.compute_gravity_alignment(acc_static_mean)
            g_w = np.array([0.0, 0.0, -acc_norm])  # perfectly balances static norm
        else:
            R_w_b0 = np.eye(3)
            g_w = np.array([0.0, 0.0, -9.80665])

        # 2. Integration loop
        R_wb = np.zeros((N, 3, 3))
        R_wb[0] = R_w_b0
        vel = np.zeros((N, 3))
        pos = np.zeros((N, 3))
        lin_acc_w = np.zeros((N, 3))

        lin_acc_w[0] = R_wb[0] @ (acc[0] - ba) + g_w

        for i in range(N - 1):
            dt = t_sec[i + 1] - t_sec[i]
            if dt <= 0:
                R_wb[i + 1] = R_wb[i]
                vel[i + 1] = vel[i]
                pos[i + 1] = pos[i]
                lin_acc_w[i + 1] = lin_acc_w[i]
                continue

            w_mid = 0.5 * ((gyr[i] - bg) + (gyr[i + 1] - bg))
            dR = self.so3_exp(w_mid * dt)
            R_wb[i + 1] = R_wb[i] @ dR

            # Gravity compensation in world frame
            acc_w_curr = R_wb[i] @ (acc[i] - ba) + g_w
            acc_w_next = R_wb[i + 1] @ (acc[i + 1] - ba) + g_w
            lin_acc_w[i + 1] = acc_w_next

            # Trapezoidal integration
            vel[i + 1] = vel[i] + 0.5 * (acc_w_curr + acc_w_next) * dt
            pos[i + 1] = pos[i] + vel[i] * dt + 0.25 * (acc_w_curr + acc_w_next) * (dt ** 2)

        # 3. Decimation for lightweight API response
        decimation = max(1, req.decimation_step)
        trajectory: list[StateEstimatePoint] = []
        for i in range(0, N, decimation):
            q = self.rot_to_quaternion(R_wb[i])
            euler = self.rot_to_euler_deg(R_wb[i])
            trajectory.append(
                StateEstimatePoint(
                    t_sec=round(float(t_sec[i]), 3),
                    position=[round(float(x), 3) for x in pos[i]],
                    velocity=[round(float(x), 3) for x in vel[i]],
                    orientation_euler_deg=euler,
                    quaternion_wxyz=q,
                    linear_accel_world=[round(float(x), 3) for x in lin_acc_w[i]],
                )
            )

        # Append last sample if not already included
        if (N - 1) % decimation != 0:
            q_last = self.rot_to_quaternion(R_wb[-1])
            euler_last = self.rot_to_euler_deg(R_wb[-1])
            trajectory.append(
                StateEstimatePoint(
                    t_sec=round(float(t_sec[-1]), 3),
                    position=[round(float(x), 3) for x in pos[-1]],
                    velocity=[round(float(x), 3) for x in vel[-1]],
                    orientation_euler_deg=euler_last,
                    quaternion_wxyz=q_last,
                    linear_accel_world=[round(float(x), 3) for x in lin_acc_w[-1]],
                )
            )

        vel_norms = np.linalg.norm(vel, axis=1)
        step_dists = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        total_dist = float(np.sum(step_dists))

        drift_disclaimer = (
            "NOTICE: IMU-only dead reckoning exhibits super-linear error accumulation "
            "(proportional to t^2 in velocity and t^3 in position) due to residual unmodeled "
            "accelerometer bias and gyro drift. Values represent relative unconstrained baseline "
            "integration, not ground-truth position."
        )

        return DeadReckoningResult(
            dataset_id=req.dataset_id,
            total_samples=N,
            duration_seconds=round(float(t_sec[-1]), 3),
            trajectory=trajectory,
            final_position_meters=[round(float(x), 3) for x in pos[-1]],
            total_distance_traveled_meters=round(total_dist, 3),
            max_velocity_m_s=round(float(np.max(vel_norms)), 3),
            drift_warning=drift_disclaimer,
            bias_used=bias_used,
        )


imu_service = ImuService()

