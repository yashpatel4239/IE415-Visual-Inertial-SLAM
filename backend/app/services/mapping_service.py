import csv
import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional, Tuple, List, Dict, Union

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R_sci

from backend.app.core.config import settings
from backend.app.models.schemas import (
    MappingRequest,
    RoomLandmark,
    RoomMapResult,
    RoomTrajectoryPoint,
    RelocalizationResult,
)
from backend.app.services.calibration_service import calibration_service

# In-memory memoization cache for room maps keyed by full request parameters
_room_map_cache: Dict[Tuple[Any, ...], RoomMapResult] = {}
_mapping_r_cb_cache: Dict[str, np.ndarray] = {}


class RoomMappingService:
    r"""Phase 4B / Milestone M5: ArUco-Based Multi-Marker Room Mapping & Relocalization Service.

    Establishes a unified metric room coordinate frame {W} anchored to a primary fiducial landmark
    (default: Marker ID 0, T_w_m0 = I_4).

    Mathematical Properties:
    - Camera Pose Inversion:
        T_w_c = T_w_m0 * T_c_m0^{-1} = [R_cm0^T | -R_cm0^T * t_cm0]
    - Multi-Marker Room Graph Construction:
        When multiple markers are visible in keyframes, newly observed marker poses are transformed:
        T_w_mk = T_w_c * T_c_mk
    - Multi-View SE(3) Pose Averaging:
        Translation: Weighted running mean by inverse reprojection error.
        Rotation: Markley's Quaternion Chordal L2 Eigenvalue Averaging on SO(3).
    - Multi-Marker Bundled Camera Tracking:
        When multiple mapped markers are co-visible, pools all 2D corners and solves bundled
        multi-point PnP in the unified room frame.
    - Loop Closure & Relocalization:
        When previously mapped landmarks are redetected, relocalizes camera pose and quantifies drift.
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

    def _get_active_camera_params(
        self,
        dataset_id: Optional[str] = None,
        target_width: Optional[int] = None,
        target_height: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        calib = calibration_service.get_active_calibration()
        if calib is None:
            raise ValueError(
                "No active camera calibration found. Camera matrix K and distortion coefficients D "
                "are required for metric PnP pose estimation."
            )

        w, h = target_width, target_height
        if (w is None or h is None) and dataset_id is not None:
            try:
                ds_dir = self._get_dataset_dir(dataset_id)
                manifest_path = ds_dir / "manifest.json"
                if manifest_path.exists():
                    with open(manifest_path, "r", encoding="utf-8") as mf:
                        mdata = json.load(mf)
                        target_res = mdata.get("camera_settings", {}).get("target_resolution", {})
                        w = target_res.get("width")
                        h = target_res.get("height")
                if w is None or h is None:
                    frames_dir = ds_dir / "frames"
                    if frames_dir.exists():
                        first_frame = next(frames_dir.glob("*.jpg"), None) or next(frames_dir.glob("*.png"), None)
                        if first_frame:
                            sample = cv2.imread(str(first_frame))
                            if sample is not None:
                                h, w = sample.shape[:2]
            except Exception:
                pass

        K, D = calibration_service.adapt_camera_matrix(calib, w, h)
        return K, D, calib.calibration_id

    @staticmethod
    def _make_cache_key(req: MappingRequest) -> Tuple[Any, ...]:
        allowed = tuple(sorted(req.allowed_marker_ids)) if req.allowed_marker_ids is not None else None
        return (
            req.dataset_id,
            req.primary_anchor_id,
            req.marker_size_m,
            req.max_reprojection_rmse_px,
            req.min_observations_for_landmark,
            allowed,
        )

    def save_room_map(
        self,
        dataset_id: str,
        room_map: Optional[RoomMapResult] = None,
        output_path: Optional[Path] = None
    ) -> Path:
        """Saves RoomMapResult to room_map.json in the dataset folder or specified path."""
        ds_dir = self._get_dataset_dir(dataset_id)
        target_path = output_path if output_path is not None else ds_dir / "room_map.json"

        if room_map is None:
            default_req = MappingRequest(dataset_id=dataset_id)
            cache_key = self._make_cache_key(default_req)
            if cache_key in _room_map_cache:
                room_map = _room_map_cache[cache_key]
            else:
                room_map = self.build_room_map(default_req)

        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(room_map.model_dump(), f, indent=2)

        return target_path

    def load_room_map(self, path_or_dataset_id: Union[str, Path]) -> RoomMapResult:
        """Loads RoomMapResult from room_map.json path or dataset folder."""
        if isinstance(path_or_dataset_id, Path) and path_or_dataset_id.is_file():
            file_path = path_or_dataset_id
        else:
            ds_str = str(path_or_dataset_id)
            candidate_path = Path(ds_str)
            if candidate_path.is_file():
                file_path = candidate_path
            else:
                ds_dir = self._get_dataset_dir(ds_str)
                file_path = ds_dir / "room_map.json"

        if not file_path.exists():
            raise FileNotFoundError(f"Saved room map not found at '{file_path}'.")

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        result = RoomMapResult(**data)
        return result

    @staticmethod
    def get_marker_3d_corners(marker_size_m: float) -> np.ndarray:
        """Returns the 4 3D corner coordinates in the marker local frame (OpenCV order: TL, TR, BR, BL)."""
        half_l = marker_size_m / 2.0
        return np.array([
            [-half_l,  half_l, 0.0],
            [ half_l,  half_l, 0.0],
            [ half_l, -half_l, 0.0],
            [-half_l, -half_l, 0.0],
        ], dtype=np.float32)

    @staticmethod
    def rot_to_quat_wxyz(R: np.ndarray) -> list[float]:
        """Converts 3x3 rotation matrix to unit quaternion [w, x, y, z] with w >= 0."""
        q_xyzw = R_sci.from_matrix(R).as_quat()  # [x, y, z, w]
        if q_xyzw[3] < 0:
            q_xyzw = -q_xyzw
        return [round(float(q_xyzw[3]), 6), round(float(q_xyzw[0]), 6),
                round(float(q_xyzw[1]), 6), round(float(q_xyzw[2]), 6)]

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
    def average_quaternions(cls, quats_xyzw: List[np.ndarray], weights: Optional[List[float]] = None) -> np.ndarray:
        r"""Solves Markley's chordal L2 quaternion average on SO(3).
        Maximizes \sum w_i (q^T q_i)^2 subject to ||q|| = 1.
        """
        if not quats_xyzw:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        if len(quats_xyzw) == 1:
            q = quats_xyzw[0] / np.linalg.norm(quats_xyzw[0])
            return q if q[3] >= 0 else -q

        if weights is None:
            weights = [1.0] * len(quats_xyzw)

        M = np.zeros((4, 4), dtype=np.float64)
        total_w = sum(weights)
        for q, w in zip(quats_xyzw, weights):
            q_norm = q / np.linalg.norm(q)
            if q_norm[3] < 0:
                q_norm = -q_norm
            M += (w / total_w) * np.outer(q_norm, q_norm)

        eigvals, eigvecs = np.linalg.eigh(M)
        q_avg = eigvecs[:, -1]
        q_avg = q_avg / np.linalg.norm(q_avg)
        if q_avg[3] < 0:
            q_avg = -q_avg
        return q_avg

    def _bridge_markers_with_imu(
        self,
        dataset_id: str,
        ds_dir: Path,
        cam_frames: list[tuple[int, int, str]],
        frame_detections: Dict[int, Dict[int, dict]],
        resolved_landmarks_Tw: Dict[int, np.ndarray],
        landmark_observations: Dict[int, list[tuple[np.ndarray, float]]],
        anchor_id: int,
        min_obs: int,
    ) -> Tuple[Dict[int, np.ndarray], list[str]]:
        """Bridges non-overlapping marker segments using 400 Hz IMU propagation and loop closure."""
        diag_notes: list[str] = []
        acc_file = ds_dir / "imu_accel.csv"
        gyr_file = ds_dir / "imu_gyro.csv"
        if not acc_file.exists() or not gyr_file.exists():
            return {}, diag_notes

        try:
            from backend.app.services.imu_service import imu_service
            from backend.app.services.es_ekf_service import es_ekf_service
            from backend.app.services.extrinsic_calibration_service import extrinsic_calibration_service
            from backend.app.models.schemas import ExtrinsicCalibrationRequest

            acc_data, gyr_data, _ = imu_service.load_imu_raw(dataset_id)
            acc_ts, acc_val = acc_data[:, 0], acc_data[:, 1:4]
            gyr_ts, gyr_val = gyr_data[:, 0], gyr_data[:, 1:4]

            if dataset_id in _mapping_r_cb_cache:
                R_cb = _mapping_r_cb_cache[dataset_id]
            else:
                ext_res = extrinsic_calibration_service.calibrate_rotational_extrinsics(
                    ExtrinsicCalibrationRequest(dataset_id=dataset_id)
                )
                R_cb = np.array(ext_res.R_c_b, dtype=np.float64)
                _mapping_r_cb_cache[dataset_id] = R_cb
        except Exception as e:
            diag_notes.append(f"IMU bridging skipped ({str(e)}).")
            return {}, diag_notes

        ts_by_f = {f_idx: ts for f_idx, ts, _ in cam_frames}

        # Group contiguous visibility segments (switching on primary observed marker)
        segments: list[tuple[int, list[int]]] = []
        cur_m: Optional[int] = None
        cur_fs: list[int] = []
        for f_idx, ts, _ in cam_frames:
            dets = frame_detections.get(f_idx, {})
            if not dets:
                continue
            best_m = min(dets.keys(), key=lambda m: dets[m]["rmse"])
            if cur_m == best_m:
                cur_fs.append(f_idx)
            else:
                if cur_m is not None and len(cur_fs) >= min_obs:
                    segments.append((cur_m, cur_fs))
                cur_m = best_m
                cur_fs = [f_idx]
        if cur_m is not None and len(cur_fs) >= min_obs:
            segments.append((cur_m, cur_fs))

        # Reorder/start at first segment containing anchor_id
        anchor_seg_idx = next((i for i, (m, _) in enumerate(segments) if m == anchor_id), None)
        if anchor_seg_idx is None:
            return {}, diag_notes
        segments = segments[anchor_seg_idx:]
        if len(segments) < 2:
            return {}, diag_notes

        # Estimate calm gyro bias from low-variance windows
        calm_gyr = []
        for i in range(0, max(1, len(gyr_val) - 200), 50):
            if len(gyr_val[i:i+200]) >= 50 and np.sum(np.std(gyr_val[i:i+200], axis=0)) < 0.06:
                calm_gyr.append(np.mean(gyr_val[i:i+200], axis=0))
        b_g = np.median(calm_gyr, axis=0) if calm_gyr else np.mean(gyr_val[:min(400, len(gyr_val))], axis=0)

        # Integrate gyro continuously from first anchor frame to produce f_to_Rwc
        f0 = segments[0][1][0]
        R_wc0 = resolved_landmarks_Tw[anchor_id][:3, :3] @ frame_detections[f0][anchor_id]["R_cm"].T
        R_wb = R_wc0 @ R_cb

        t_to_f = {ts: f_idx for f_idx, ts, _ in cam_frames}
        valid_cam_ts = sorted(t_to_f.keys())
        f_to_Rwc: Dict[int, np.ndarray] = {}
        cam_ptr = 0
        for k in range(len(gyr_ts) - 1):
            t_k, t_k1 = gyr_ts[k], gyr_ts[k + 1]
            while cam_ptr < len(valid_cam_ts) and valid_cam_ts[cam_ptr] <= t_k:
                f_to_Rwc[t_to_f[valid_cam_ts[cam_ptr]]] = R_wb @ R_cb.T
                cam_ptr += 1
            dt = (t_k1 - t_k) * 1e-9
            if 0.0 < dt < 0.05:
                w = 0.5 * (gyr_val[k] + gyr_val[k + 1]) - b_g
                R_wb = R_wb @ es_ekf_service.so3_exp(w * dt)
        while cam_ptr < len(valid_cam_ts):
            f_to_Rwc[t_to_f[valid_cam_ts[cam_ptr]]] = R_wb @ R_cb.T
            cam_ptr += 1

        # Apply smooth SLERP rotation loop-closure if anchor_id reappears in a later segment
        for m, fs in segments[1:]:
            if m == anchor_id:
                f_ret = min(fs, key=lambda fx: frame_detections[fx][anchor_id]["rmse"])
                R_ret_pnp = resolved_landmarks_Tw[anchor_id][:3, :3] @ frame_detections[f_ret][anchor_id]["R_cm"].T
                R_ret_gyr = f_to_Rwc[f_ret]
                dR_loop = R_ret_gyr.T @ R_ret_pnp
                rotvec_loop = es_ekf_service.so3_log(dR_loop)
                t_s0, t_sret = ts_by_f[f0], ts_by_f[f_ret]
                for f in f_to_Rwc:
                    alpha = float(np.clip((ts_by_f[f] - t_s0) / max(1.0, t_sret - t_s0), 0.0, 1.0))
                    f_to_Rwc[f] = f_to_Rwc[f] @ es_ekf_service.so3_exp(alpha * rotvec_loop)
                diag_notes.append(
                    f"IMU gyro loop rotation correction applied ({np.degrees(np.linalg.norm(rotvec_loop)):.2f} deg at return to ID {anchor_id})."
                )
                break

        # Estimate gravity g_w and static accelerometer bias b_a over calm frames
        g_samples = []
        for _, fs in segments:
            for f in fs[::3]:
                ts = ts_by_f[f]
                ia = int(np.searchsorted(acc_ts, ts))
                ig = int(np.searchsorted(gyr_ts, ts))
                if 10 <= ia < len(acc_ts) - 10 and 10 <= ig < len(gyr_ts) - 10:
                    g_mag = float(np.linalg.norm(np.mean(gyr_val[ig-10:ig+10], axis=0) - b_g))
                    a_mean = np.mean(acc_val[ia-10:ia+10], axis=0)
                    if g_mag < 0.25 and abs(float(np.linalg.norm(a_mean)) - 9.81) < 0.25:
                        R_wb_f = f_to_Rwc[f] @ R_cb
                        g_samples.append(-R_wb_f @ a_mean)

        if g_samples:
            g_w_avg = np.mean(g_samples, axis=0)
            g_w = 9.80665 * (g_w_avg / np.linalg.norm(g_w_avg))
        else:
            a0 = np.mean(acc_val[:min(200, len(acc_val))], axis=0)
            R_wb0 = f_to_Rwc[f0] @ R_cb
            g_w = -9.80665 * (R_wb0 @ (a0 / max(1e-6, float(np.linalg.norm(a0)))))

        ba_resids = []
        for _, fs in segments:
            for f in fs[::3]:
                ts = ts_by_f[f]
                ia = int(np.searchsorted(acc_ts, ts))
                ig = int(np.searchsorted(gyr_ts, ts))
                if 10 <= ia < len(acc_ts) - 10 and 10 <= ig < len(gyr_ts) - 10:
                    g_mag = float(np.linalg.norm(np.mean(gyr_val[ig-10:ig+10], axis=0) - b_g))
                    a_mean = np.mean(acc_val[ia-10:ia+10], axis=0)
                    if g_mag < 0.25 and abs(float(np.linalg.norm(a_mean)) - 9.81) < 0.25:
                        R_wb_f = f_to_Rwc[f] @ R_cb
                        ba_resids.append(a_mean + R_wb_f.T @ g_w)
        b_a = np.mean(ba_resids, axis=0) if ba_resids else np.zeros(3, dtype=np.float64)

        cam_f_list = [f for f, _, _ in cam_frames if f in f_to_Rwc]
        cam_t_arr = np.array([ts_by_f[f] for f in cam_f_list], dtype=np.float64)

        def get_Rwb_at_ts(ts_val: float) -> np.ndarray:
            idx = int(np.searchsorted(cam_t_arr, ts_val))
            idx = max(1, min(len(cam_f_list) - 1, idx))
            f_a, f_b = cam_f_list[idx - 1], cam_f_list[idx]
            t_a, t_b = cam_t_arr[idx - 1], cam_t_arr[idx]
            alpha = float(np.clip((ts_val - t_a) / max(1.0, t_b - t_a), 0.0, 1.0))
            Ra = f_to_Rwc[f_a] @ R_cb
            Rb = f_to_Rwc[f_b] @ R_cb
            return Ra @ es_ekf_service.so3_exp(alpha * es_ekf_service.so3_log(Ra.T @ Rb))

        # Chain marker positions across blind gaps via exit velocity + IMU propagation
        marker_pos: Dict[int, np.ndarray] = {anchor_id: resolved_landmarks_Tw[anchor_id][:3, 3].copy()}
        marker_rot: Dict[int, np.ndarray] = {anchor_id: resolved_landmarks_Tw[anchor_id][:3, :3].copy()}
        gap_records: list[tuple[int, int, float]] = []
        loop_err_vec: Optional[np.ndarray] = None

        for idx_seg in range(len(segments) - 1):
            m_prev, fs_prev = segments[idx_seg]
            m_next, fs_next = segments[idx_seg + 1]
            if m_prev not in marker_pos:
                continue

            p_wm_prev = marker_pos[m_prev]
            tail_fs = fs_prev[-min(12, len(fs_prev)):]
            pts_tail = np.array([p_wm_prev - f_to_Rwc[f] @ frame_detections[f][m_prev]["t_cm"] for f in tail_fs])
            ts_tail = np.array([(ts_by_f[f] - ts_by_f[tail_fs[0]]) * 1e-9 for f in tail_fs])

            if len(ts_tail) >= 3 and ts_tail[-1] > 0.05:
                A = np.column_stack([ts_tail, np.ones_like(ts_tail)])
                v_exit = np.linalg.lstsq(A, pts_tail, rcond=None)[0][0]
            else:
                v_exit = np.zeros(3)
            if np.linalg.norm(v_exit) > 1.2:
                v_exit = v_exit * (1.2 / np.linalg.norm(v_exit))

            p_exit = pts_tail[-1]
            t_exit = ts_by_f[fs_prev[-1]]
            t_enter = ts_by_f[fs_next[0]]
            dt_gap = (t_enter - t_exit) * 1e-9

            ia1 = int(np.searchsorted(acc_ts, t_exit, side="left"))
            ia2 = int(np.searchsorted(acc_ts, t_enter, side="right"))
            p_cur = p_exit.copy()
            v_cur = v_exit.copy()
            for k in range(ia1, min(ia2, len(acc_ts) - 1)):
                dt_k = (acc_ts[k + 1] - acc_ts[k]) * 1e-9
                if not (0.0 < dt_k < 0.05):
                    continue
                Rw_k = get_Rwb_at_ts(acc_ts[k])
                Rw_k1 = get_Rwb_at_ts(acc_ts[k + 1])
                a_mid = 0.5 * (acc_val[k] + acc_val[k + 1]) - b_a
                acc_w = 0.5 * (Rw_k + Rw_k1) @ a_mid + g_w
                p_cur = p_cur + v_cur * dt_k + 0.5 * acc_w * (dt_k ** 2)
                v_cur = v_cur + acc_w * dt_k

            d_enter = frame_detections[fs_next[0]][m_next]
            p_wm_next = p_cur + f_to_Rwc[fs_next[0]] @ d_enter["t_cm"]
            gap_records.append((m_prev, m_next, max(0.05, dt_gap)))

            if m_next == anchor_id:
                loop_err_vec = p_wm_next - marker_pos[anchor_id]
            elif m_next not in marker_pos:
                marker_pos[m_next] = p_wm_next
                # First-pass marker orientation from lowest-RMSE / unambiguous views, then refine across all views
                quats = []
                weights = []
                for f in fs_next:
                    det = frame_detections[f][m_next]
                    R_wm_f = f_to_Rwc[f] @ det["R_cm"]
                    quats.append(R_sci.from_matrix(R_wm_f).as_quat())
                    weights.append(1.0 / max(det["rmse"], 0.1))
                q_init = self.average_quaternions(quats, weights)
                R_wm_ref = R_sci.from_quat(q_init).as_matrix()

                # Second pass: select IPPE branch closest to R_wm_ref on every frame
                quats_ref = []
                weights_ref = []
                for f in fs_next:
                    det = frame_detections[f][m_next]
                    R_wc_f = f_to_Rwc[f]
                    R_cm_use = det["R_cm"]
                    rmse_use = det["rmse"]
                    cands = det.get("candidates")
                    if cands and len(cands) > 1:
                        best_ang = 1e9
                        for R_c_cand, _, rmse_c in cands:
                            ang = float(np.linalg.norm(R_sci.from_matrix(R_wm_ref.T @ (R_wc_f @ R_c_cand)).as_rotvec()))
                            if ang < best_ang:
                                best_ang = ang
                                R_cm_use = R_c_cand
                                rmse_use = rmse_c
                    quats_ref.append(R_sci.from_matrix(R_wc_f @ R_cm_use).as_quat())
                    weights_ref.append(1.0 / max(rmse_use, 0.1))
                q_avg = self.average_quaternions(quats_ref, weights_ref)
                marker_rot[m_next] = R_sci.from_quat(q_avg).as_matrix()

        # Apply weighted loop-closure distribution if loop closed back to anchor
        if loop_err_vec is not None and gap_records:
            weights_arr = np.array([g[2] for g in gap_records], dtype=np.float64)
            cum_w = np.cumsum(weights_arr) / max(1e-6, float(np.sum(weights_arr)))
            corrected = set()
            for i, (_, m_id, _) in enumerate(gap_records[:-1]):
                if m_id in marker_pos and m_id != anchor_id and m_id not in corrected:
                    marker_pos[m_id] = marker_pos[m_id] - cum_w[i] * loop_err_vec
                    corrected.add(m_id)
            diag_notes.append(
                f"Pose-graph loop-closure translation correction distributed ({np.linalg.norm(loop_err_vec):.3f} m residual closed)."
            )

        # Populate resolved_landmarks_Tw and landmark_observations
        for mid, pos in marker_pos.items():
            if mid not in resolved_landmarks_Tw:
                T_res = np.eye(4, dtype=np.float64)
                T_res[:3, :3] = marker_rot.get(mid, np.eye(3))
                T_res[:3, 3] = pos
                resolved_landmarks_Tw[mid] = T_res
                obs_entries = []
                for f_idx, dets in frame_detections.items():
                    if mid in dets:
                        obs_entries.append((T_res, dets[mid]["rmse"]))
                landmark_observations[mid] = obs_entries

        diag_notes.append(
            f"IMU gap bridging resolved {len(resolved_landmarks_Tw)} total landmarks across non-overlapping segments."
        )
        return f_to_Rwc, diag_notes

    @staticmethod
    def _detection_cache_path(ds_dir: Path, calib_id: str, marker_size_m: float) -> Path:
        safe_calib = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in calib_id)
        size_mm = int(round(marker_size_m * 1000.0))
        return ds_dir / f"aruco_cache_{safe_calib}_{size_mm}mm.json"

    def _detect_or_load_aruco_frames(
        self,
        ds_dir: Path,
        cam_frames: list[tuple[int, int, str]],
        K: np.ndarray,
        D: np.ndarray,
        calib_id: str,
        marker_size_m: float,
        allowed_ids: Optional[set[int]],
        max_rmse_px: float,
        progress_callback: Optional[Callable[[int, str, str], None]] = None,
    ) -> Tuple[Dict[int, Dict[int, dict]], Dict[int, int], bool]:
        """Loads cached per-frame ArUco detections & PnP poses from disk or computes in parallel."""
        cache_path = self._detection_cache_path(ds_dir, calib_id, marker_size_m)
        raw_frames: Optional[Dict[int, list]] = None
        cache_hit = False

        if cache_path.is_file():
            try:
                if progress_callback:
                    progress_callback(15, "ARUDO_CACHE", "Loading cached ArUco detections from disk...")
                with open(cache_path, "r", encoding="utf-8") as cf:
                    payload = json.load(cf)
                if (
                    payload.get("calib_id") == calib_id
                    and abs(float(payload.get("marker_size_m", 0.0)) - marker_size_m) < 1e-6
                    and int(payload.get("total_frames", -1)) == len(cam_frames)
                ):
                    raw_frames = {int(k): v for k, v in payload.get("frames", {}).items()}
                    cache_hit = True
            except Exception:
                raw_frames = None

        if raw_frames is None:
            obj_pts = self.get_marker_3d_corners(marker_size_m)
            raw_frames = {}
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

            def _process_one(item: tuple[int, int, str]) -> tuple[int, list]:
                f_idx, _, fname = item
                img_path = ds_dir / fname
                if not img_path.exists():
                    return f_idx, []
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    return f_idx, []

                corners, ids, _ = _get_thread_detector().detectMarkers(img)
                if ids is None or len(ids) == 0:
                    return f_idx, []

                entries = []
                seen_m = set()
                for i, mid_raw in enumerate(ids.flatten()):
                    mid = int(mid_raw)
                    if mid in seen_m:
                        continue
                    seen_m.add(mid)
                    c_2d = corners[i][0].astype(np.float32)

                    n_sol, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                        obj_pts, c_2d, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE
                    )
                    cands_ser = []
                    if n_sol > 0:
                        for rv, tv in zip(rvecs, tvecs):
                            proj_pts, _ = cv2.projectPoints(obj_pts, rv, tv, K, D)
                            rmse_c = float(np.sqrt(np.mean(np.sum((c_2d - proj_pts.reshape(-1, 2)) ** 2, axis=1))))
                            R_c, _ = cv2.Rodrigues(rv)
                            cands_ser.append([
                                [round(float(x), 7) for x in R_c.flatten()],
                                [round(float(x), 6) for x in tv.flatten()],
                                round(rmse_c, 4),
                            ])
                    else:
                        succ, rv, tv = cv2.solvePnP(obj_pts, c_2d, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
                        if succ:
                            proj_pts, _ = cv2.projectPoints(obj_pts, rv, tv, K, D)
                            rmse_c = float(np.sqrt(np.mean(np.sum((c_2d - proj_pts.reshape(-1, 2)) ** 2, axis=1))))
                            R_c, _ = cv2.Rodrigues(rv)
                            cands_ser.append([
                                [round(float(x), 7) for x in R_c.flatten()],
                                [round(float(x), 6) for x in tv.flatten()],
                                round(rmse_c, 4),
                            ])

                    if cands_ser:
                        entries.append([
                            mid,
                            [[round(float(x), 3) for x in pt] for pt in c_2d],
                            cands_ser,
                        ])
                return f_idx, entries

            total = len(cam_frames)
            workers = min(6, os.cpu_count() or 4)
            completed = 0
            last_reported_pct = 5
            if progress_callback:
                progress_callback(5, "ARUCO_DETECTION", f"Detecting ArUco markers across {total} frames...")

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_process_one, item) for item in cam_frames]
                for fut in as_completed(futures):
                    f_idx, entries = fut.result()
                    if entries:
                        raw_frames[f_idx] = entries
                    completed += 1
                    if progress_callback and total > 0:
                        pct = 5 + int((completed / total) * 55)
                        if pct >= last_reported_pct + 5 or completed == total:
                            last_reported_pct = pct
                            progress_callback(
                                pct,
                                "ARUCO_DETECTION",
                                f"Detecting ArUco markers ({completed}/{total} frames)...",
                            )

            # Persist detection cache to disk so subsequent mapping / EKF / extrinsic calls skip image scanning
            try:
                serializable = {
                    "calib_id": calib_id,
                    "marker_size_m": marker_size_m,
                    "total_frames": len(cam_frames),
                    "frames": {str(k): v for k, v in sorted(raw_frames.items())},
                }
                with open(cache_path, "w", encoding="utf-8") as cf:
                    json.dump(serializable, cf)
            except Exception:
                pass

        # Reconstruct filtered frame_detections dict from raw_frames
        frame_detections: Dict[int, Dict[int, dict]] = {}
        detection_counts_by_id: Dict[int, int] = {}

        for f_idx, entries in raw_frames.items():
            valid_dets_in_frame: Dict[int, dict] = {}
            for mid_raw, corners_list, cands_ser in entries:
                mid = int(mid_raw)
                if allowed_ids is not None and mid not in allowed_ids:
                    continue
                if mid in valid_dets_in_frame:
                    continue

                candidates = [
                    (
                        np.array(R_flat, dtype=np.float64).reshape(3, 3),
                        np.array(t_list, dtype=np.float64),
                        float(rmse_val),
                    )
                    for R_flat, t_list, rmse_val in cands_ser
                ]
                if candidates:
                    best_R, best_t, best_rmse = min(candidates, key=lambda c: c[2])
                    if best_rmse <= max_rmse_px:
                        valid_dets_in_frame[mid] = {
                            "corners_2d": np.array(corners_list, dtype=np.float32),
                            "R_cm": best_R,
                            "t_cm": best_t,
                            "rmse": best_rmse,
                            "candidates": candidates,
                            "amb_ratio": 1.0,
                        }
                        detection_counts_by_id[mid] = detection_counts_by_id.get(mid, 0) + 1

            if valid_dets_in_frame:
                frame_detections[f_idx] = valid_dets_in_frame

        return frame_detections, detection_counts_by_id, cache_hit

    def build_room_map(
        self,
        req: MappingRequest,
        progress_callback: Optional[Callable[[int, str, str], None]] = None,
    ) -> RoomMapResult:
        """Executes multi-marker room mapping and camera trajectory tracking across the dataset."""
        if getattr(req, "use_saved_map", False):
            try:
                saved_map = self.load_room_map(getattr(req, "saved_map_path", None) or req.dataset_id)
                if progress_callback:
                    progress_callback(100, "DONE", "Loaded saved room map from disk.")
                return saved_map
            except FileNotFoundError:
                pass

        cache_key = self._make_cache_key(req)
        if cache_key in _room_map_cache:
            if progress_callback:
                progress_callback(100, "DONE", "Loaded room map from memory cache.")
            return _room_map_cache[cache_key]

        if progress_callback:
            progress_callback(2, "INIT", f"Loading calibration and frame index for {req.dataset_id}...")

        ds_dir = self._get_dataset_dir(req.dataset_id)
        K, D, calib_id = self._get_active_camera_params(dataset_id=req.dataset_id)
        obj_pts = self.get_marker_3d_corners(req.marker_size_m)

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

        allowed_ids: Optional[set[int]] = (
            set(req.allowed_marker_ids) if req.allowed_marker_ids is not None else None
        )

        # Pass 1: Detect or load disk-cached markers across all frames
        frame_detections, detection_counts_by_id, cache_hit = self._detect_or_load_aruco_frames(
            ds_dir=ds_dir,
            cam_frames=cam_frames,
            K=K,
            D=D,
            calib_id=calib_id,
            marker_size_m=req.marker_size_m,
            allowed_ids=allowed_ids,
            max_rmse_px=req.max_reprojection_rmse_px,
            progress_callback=progress_callback,
        )
        if progress_callback:
            progress_callback(65, "COVISIBILITY", "Solving marker graph and co-visibility relationships...")

        # Enforce minimum observation rule per marker (fallback to all observed if small synthetic dataset)
        eligible_ids = {
            mid for mid, cnt in detection_counts_by_id.items() if cnt >= req.min_observations_for_landmark
        }
        if eligible_ids:
            filtered_detections: Dict[int, Dict[int, dict]] = {}
            for f_idx, dets in frame_detections.items():
                kept = {mid: d for mid, d in dets.items() if mid in eligible_ids}
                if kept:
                    filtered_detections[f_idx] = kept
            frame_detections = filtered_detections
        else:
            eligible_ids = set(detection_counts_by_id.keys())

        # Determine Primary Anchor Marker ID: prefer requested / ID 0 if it meets threshold, else most detections
        preferred_anchor = req.primary_anchor_id if req.primary_anchor_id is not None else 0
        if preferred_anchor in eligible_ids:
            anchor_id: Optional[int] = preferred_anchor
        elif 0 in eligible_ids:
            anchor_id = 0
        elif eligible_ids:
            anchor_id = max(eligible_ids, key=lambda m: (detection_counts_by_id.get(m, 0), -m))
        else:
            anchor_id = None

        if anchor_id is None or not frame_detections:
            return RoomMapResult(
                dataset_id=req.dataset_id,
                status="FAILED",
                world_frame_definition="NONE",
                primary_anchor_marker_id=-1,
                total_frames_processed=len(cam_frames),
                frames_with_detections=0,
                landmarks_count=0,
                landmarks=[],
                trajectory_points_count=0,
                trajectory=[],
                mean_trajectory_reprojection_rmse=0.0,
                multi_marker_bundle_count=0,
                diagnostics=["No ArUco markers detected across dataset frames."],
                warnings=["Cannot construct room map without marker detections."],
            )

        # Pass 2A: Initialize Room Map with Primary Anchor at Origin and resolve co-visible markers
        landmark_observations: Dict[int, list[tuple[np.ndarray, float]]] = {}
        landmark_observations[anchor_id] = [(np.eye(4, dtype=np.float64), 0.0)]

        resolved_landmarks_Tw: Dict[int, np.ndarray] = {
            anchor_id: np.eye(4, dtype=np.float64)
        }

        changed = True
        iteration = 0
        while changed and iteration < 10:
            changed = False
            iteration += 1

            for f_idx, dets in frame_detections.items():
                known_in_frame = [mid for mid in dets if mid in resolved_landmarks_Tw]
                unknown_in_frame = [mid for mid in dets if mid not in resolved_landmarks_Tw]

                if not known_in_frame or not unknown_in_frame:
                    continue

                best_known = min(known_in_frame, key=lambda mid: dets[mid]["rmse"])
                T_w_mk_known = resolved_landmarks_Tw[best_known]
                R_cm_known = dets[best_known]["R_cm"]
                t_cm_known = dets[best_known]["t_cm"]

                R_wc = T_w_mk_known[:3, :3] @ R_cm_known.T
                t_wc = T_w_mk_known[:3, 3] - R_wc @ t_cm_known
                T_wc = np.eye(4)
                T_wc[:3, :3] = R_wc
                T_wc[:3, 3] = t_wc

                for unk_id in unknown_in_frame:
                    R_cm_unk = dets[unk_id]["R_cm"]
                    t_cm_unk = dets[unk_id]["t_cm"]
                    rmse_unk = dets[unk_id]["rmse"]

                    T_c_unk = np.eye(4)
                    T_c_unk[:3, :3] = R_cm_unk
                    T_c_unk[:3, 3] = t_cm_unk

                    T_w_unk = T_wc @ T_c_unk
                    landmark_observations.setdefault(unk_id, []).append((T_w_unk, rmse_unk))

            for mid, obs_list in landmark_observations.items():
                if mid not in resolved_landmarks_Tw and len(obs_list) >= req.min_observations_for_landmark:
                    t_avg = np.mean([obs[0][:3, 3] for obs in obs_list], axis=0)
                    q_list = [R_sci.from_matrix(obs[0][:3, :3]).as_quat() for obs in obs_list]
                    weights = [1.0 / max(obs[1], 0.1) for obs in obs_list]
                    q_avg = self.average_quaternions(q_list, weights)
                    R_avg = R_sci.from_quat(q_avg).as_matrix()

                    T_resolved = np.eye(4)
                    T_resolved[:3, :3] = R_avg
                    T_resolved[:3, 3] = t_avg
                    resolved_landmarks_Tw[mid] = T_resolved
                    changed = True

        # Pass 2B: If valid markers remain unresolved (non-co-visible transitions), bridge with IMU + loop closure
        f_to_Rwc_imu: Dict[int, np.ndarray] = {}
        imu_bridge_notes: list[str] = []
        unresolved_valid = [m for m in eligible_ids if m not in resolved_landmarks_Tw]
        if unresolved_valid:
            if progress_callback:
                progress_callback(75, "IMU_BRIDGING", f"Bridging {len(unresolved_valid)} non-covisible marker(s) with IMU...")
            f_to_Rwc_imu, imu_bridge_notes = self._bridge_markers_with_imu(
                dataset_id=req.dataset_id,
                ds_dir=ds_dir,
                cam_frames=cam_frames,
                frame_detections=frame_detections,
                resolved_landmarks_Tw=resolved_landmarks_Tw,
                landmark_observations=landmark_observations,
                anchor_id=anchor_id,
                min_obs=req.min_observations_for_landmark,
            )

        # Pass 3: Estimate Camera Trajectory in Room Frame {W}
        if progress_callback:
            progress_callback(88, "TRAJECTORY", "Reconstructing camera trajectory & bundle-adjusted poses...")
        trajectory: list[RoomTrajectoryPoint] = []
        bundle_count = 0
        traj_rmse_list: list[float] = []

        for f_idx, ts, fname in cam_frames:
            dets = frame_detections.get(f_idx, {})
            visible_mapped_markers = [mid for mid in dets if mid in resolved_landmarks_Tw]

            if not visible_mapped_markers:
                continue

            if len(visible_mapped_markers) >= 2:
                bundle_count += 1
                all_3d_pts = []
                all_2d_pts = []
                for mid in visible_mapped_markers:
                    T_w_m = resolved_landmarks_Tw[mid]
                    corners_w = (T_w_m[:3, :3] @ obj_pts.T).T + T_w_m[:3, 3]
                    all_3d_pts.append(corners_w)
                    all_2d_pts.append(dets[mid]["corners_2d"])

                pts_3d = np.vstack(all_3d_pts).astype(np.float32)
                pts_2d = np.vstack(all_2d_pts).astype(np.float32)

                succ, rvec_cw, tvec_cw = cv2.solvePnP(pts_3d, pts_2d, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
                if succ:
                    R_cw, _ = cv2.Rodrigues(rvec_cw)
                    R_wc = R_cw.T
                    t_wc = -R_cw.T @ tvec_cw.reshape(3)

                    proj_pts, _ = cv2.projectPoints(pts_3d, rvec_cw, tvec_cw, K, D)
                    rmse = float(np.sqrt(np.mean(np.sum((pts_2d - proj_pts.reshape(-1, 2)) ** 2, axis=1))))
                else:
                    best_id = min(visible_mapped_markers, key=lambda m: dets[m]["rmse"])
                    T_w_m = resolved_landmarks_Tw[best_id]
                    R_cm = dets[best_id]["R_cm"]
                    t_cm = dets[best_id]["t_cm"]
                    R_wc = T_w_m[:3, :3] @ R_cm.T
                    t_wc = T_w_m[:3, 3] - R_wc @ t_cm
                    rmse = dets[best_id]["rmse"]
            else:
                mid = visible_mapped_markers[0]
                T_w_m = resolved_landmarks_Tw[mid]
                det = dets[mid]
                R_cm = det["R_cm"]
                t_cm = det["t_cm"]
                rmse = det["rmse"]

                # Disambiguate IPPE planar flip if smooth gyro orientation is available
                if f_idx in f_to_Rwc_imu and det.get("candidates") and len(det["candidates"]) > 1:
                    R_wc_target = f_to_Rwc_imu[f_idx]
                    best_ang = 1e9
                    for R_c_cand, t_c_cand, rmse_c in det["candidates"]:
                        if rmse_c <= req.max_reprojection_rmse_px:
                            R_wc_cand = T_w_m[:3, :3] @ R_c_cand.T
                            ang = float(np.linalg.norm(R_sci.from_matrix(R_wc_target.T @ R_wc_cand).as_rotvec()))
                            if ang < best_ang:
                                best_ang = ang
                                R_cm, t_cm, rmse = R_c_cand, t_c_cand, rmse_c

                R_wc = T_w_m[:3, :3] @ R_cm.T
                t_wc = T_w_m[:3, 3] - R_wc @ t_cm

            traj_rmse_list.append(rmse)
            trajectory.append(
                RoomTrajectoryPoint(
                    frame_index=f_idx,
                    timestamp_nanos=ts,
                    position_world=[round(float(x), 4) for x in t_wc],
                    orientation_quat_wxyz=self.rot_to_quat_wxyz(R_wc),
                    orientation_euler_deg=self.rot_to_euler_deg(R_wc),
                    observed_marker_ids=visible_mapped_markers,
                    reprojection_rmse_px=round(rmse, 3),
                    status="TRACKED",
                )
            )

        # Construct Room Landmarks List
        landmarks_result: list[RoomLandmark] = []
        for mid, T_w_m in resolved_landmarks_Tw.items():
            obs = landmark_observations.get(mid, [])
            if mid == anchor_id:
                anchor_rmses = [
                    frame_detections[f][anchor_id]["rmse"]
                    for f in frame_detections
                    if anchor_id in frame_detections[f]
                ]
                mean_rmse = float(np.mean(anchor_rmses)) if anchor_rmses else 0.0
            else:
                mean_rmse = float(np.mean([o[1] for o in obs])) if obs else 0.0
            corners_w = (T_w_m[:3, :3] @ obj_pts.T).T + T_w_m[:3, 3]

            landmarks_result.append(
                RoomLandmark(
                    marker_id=mid,
                    position_world=[round(float(x), 4) for x in T_w_m[:3, 3]],
                    orientation_quat_wxyz=self.rot_to_quat_wxyz(T_w_m[:3, :3]),
                    orientation_euler_deg=self.rot_to_euler_deg(T_w_m[:3, :3]),
                    observation_count=detection_counts_by_id.get(mid, len(obs)),
                    mean_reprojection_rmse_px=round(mean_rmse, 3),
                    planar_ambiguity_ratio=1.0,
                    is_primary_anchor=(mid == anchor_id),
                    corner_positions_world=[[round(float(c), 4) for c in pt] for pt in corners_w],
                    status="ANCHOR_ORIGIN" if mid == anchor_id else "ESTIMATED",
                )
            )

        landmarks_result.sort(key=lambda lm: lm.marker_id)
        mean_traj_rmse = float(np.mean(traj_rmse_list)) if traj_rmse_list else 0.0

        diagnostics = [
            f"Room Frame World Origin anchored to primary marker ID {anchor_id}.",
            f"Total unique landmarks resolved: {len(landmarks_result)}.",
            f"Frames with valid pose tracking: {len(trajectory)} of {len(cam_frames)} total frames.",
            f"Multi-marker bundle adjustment frames: {bundle_count}.",
            f"Mean camera trajectory reprojection RMSE: {mean_traj_rmse:.3f} px.",
            *imu_bridge_notes,
        ]

        warnings: list[str] = []
        if len(landmarks_result) == 1:
            warnings.append(
                f"Single-marker dataset: Room map contains only primary anchor ID {anchor_id}. "
                "Multi-marker room geometry requires physical recording with 6-10 distributed markers."
            )

        map_result = RoomMapResult(
            dataset_id=req.dataset_id,
            status="SUCCESS",
            world_frame_definition=f"PRIMARY_ARUCO_ORIGIN (Marker ID {anchor_id}: X-right, Y-down, Z-out)",
            primary_anchor_marker_id=anchor_id,
            total_frames_processed=len(cam_frames),
            frames_with_detections=len(frame_detections),
            landmarks_count=len(landmarks_result),
            landmarks=landmarks_result,
            trajectory_points_count=len(trajectory),
            trajectory=trajectory,
            mean_trajectory_reprojection_rmse=round(mean_traj_rmse, 3),
            multi_marker_bundle_count=bundle_count,
            diagnostics=diagnostics,
            warnings=warnings,
        )
        _room_map_cache[cache_key] = map_result
        if progress_callback:
            progress_callback(96, "SAVING", "Saving room map to disk...")
        try:
            self.save_room_map(req.dataset_id, map_result)
        except Exception:
            pass
        if progress_callback:
            progress_callback(100, "COMPLETED", f"Room map complete ({len(landmarks_result)} landmarks, {len(trajectory)} poses).")
        return map_result

    def relocalize_pose(
        self,
        corners_2d_dict: Dict[int, np.ndarray],
        resolved_landmarks_Tw: Dict[int, np.ndarray],
        marker_size_m: float = 0.100,
    ) -> RelocalizationResult:
        """Relocalizes camera pose when tracking is lost using observed mapped markers."""
        K, D, _ = self._get_active_camera_params()
        obj_pts = self.get_marker_3d_corners(marker_size_m)

        known_mids = [m for m in corners_2d_dict if m in resolved_landmarks_Tw]
        if not known_mids:
            return RelocalizationResult(
                frame_index=-1,
                relocalized=False,
                observed_marker_ids=list(corners_2d_dict.keys()),
                message="Relocalization failed: No visible markers match the established room map.",
            )

        all_3d = []
        all_2d = []
        for mid in known_mids:
            T_w_m = resolved_landmarks_Tw[mid]
            corners_w = (T_w_m[:3, :3] @ obj_pts.T).T + T_w_m[:3, 3]
            all_3d.append(corners_w)
            all_2d.append(corners_2d_dict[mid])

        pts_3d = np.vstack(all_3d).astype(np.float32)
        pts_2d = np.vstack(all_2d).astype(np.float32)

        succ, rvec, tvec = cv2.solvePnP(pts_3d, pts_2d, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
        if not succ:
            return RelocalizationResult(
                frame_index=-1,
                relocalized=False,
                observed_marker_ids=known_mids,
                message="Relocalization failed: PnP solver did not converge.",
            )

        R_cw, _ = cv2.Rodrigues(rvec)
        R_wc = R_cw.T
        t_wc = -R_cw.T @ tvec.reshape(3)

        proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, D)
        rmse = float(np.sqrt(np.mean(np.sum((pts_2d - proj.reshape(-1, 2)) ** 2, axis=1))))

        return RelocalizationResult(
            frame_index=0,
            relocalized=True,
            observed_marker_ids=known_mids,
            position_world=[round(float(x), 4) for x in t_wc],
            orientation_euler_deg=self.rot_to_euler_deg(R_wc),
            reprojection_rmse_px=round(rmse, 3),
            drift_relative_to_dead_reckoning_m=None,
            message=f"Relocalization successful against {len(known_mids)} landmark(s) with RMSE {rmse:.2f} px.",
        )


room_mapping_service = RoomMappingService()
