"""
IE415 Visual-Inertial SLAM - Trajectory Evaluation & Benchmarking Service
Computes rigorous quantitative metrics:
- SE(3) Umeyama alignment and ATE RMSE / Mean / Median
- Scale-aligned Sim(3) ATE RMSE for monocular VO
- Relative Pose Error (RPE) translation RMSE
- Endpoint drift in metres and as percentage of path length (strictly for closed-loop datasets)
- Drift per metre travelled (strictly for closed-loop datasets)
- Real loop-closure residuals from pre-update innovations on re-observed landmarks (gap >= 2.0s)
- Filter stability jitter metric: mean position jump per visual update
- Marker detection success rate
- Runtime and real-time execution factor
"""

from dataclasses import dataclass
import json
import time
import math
import csv
from pathlib import Path
from typing import Callable, Optional, Dict, Any, List, Tuple, Union
import numpy as np
from scipy.spatial.transform import Rotation as R_sci

from backend.app.core.config import settings
from backend.app.models.schemas import (
    EvaluationRequest,
    DatasetEvaluationResult,
    TrajectoryEvaluationMetrics,
    DeadReckoningRequest,
    EsEkfRequest,
    MarkerInnovationLog,
    RoomMapResult,
    DetectedStopInfo,
    WaypointStopMatch,
)
from backend.app.services.dataset_service import dataset_service
from backend.app.services.imu_service import imu_service
from backend.app.services.es_ekf_service import es_ekf_service
from backend.app.services.vision_service import vision_service
from backend.app.services.mapping_service import room_mapping_service, MappingRequest


@dataclass
class ParsedGroundTruth:
    gt_type: str  # "trajectory", "landmarks", "waypoints"
    trajectory_points: Optional[np.ndarray] = None
    trajectory_timestamps: Optional[np.ndarray] = None
    landmarks: Optional[Dict[int, np.ndarray]] = None  # marker_id -> [x, y, z]
    waypoints: Optional[List[Dict[str, Any]]] = None   # [{"id": str, "pos": np.ndarray, "t_sec": float}]
    alignment_stated: str = "Identity alignment in Marker 0 world frame (origin T_wm0 = I)"
    notes: str = ""


class EvaluationService:
    """Service for quantitative trajectory benchmarking, SE(3) Umeyama alignment, and loop-closure metrics."""

    def _get_dataset_dir(self, dataset_id: str) -> Path:
        primary = settings.EXTRACTED_DIR / dataset_id
        if primary.exists():
            return primary
        fallback = settings.FALLBACK_DATA_DIR / "extracted" / dataset_id
        if fallback.exists():
            return fallback
        raise FileNotFoundError(f"Dataset directory '{dataset_id}' not found in primary or fallback storage.")

    def save_evaluation_result(self, dataset_id: str, result: DatasetEvaluationResult) -> Path:
        """Persists benchmark evaluation result to evaluation_result.json and evaluation_metrics.csv on disk."""
        ds_dir = self._get_dataset_dir(dataset_id)
        json_path = ds_dir / "evaluation_result.json"
        csv_path = ds_dir / "evaluation_metrics.csv"
        result.saved_metrics_json_path = str(json_path)
        result.saved_metrics_csv_path = str(csv_path)

        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            fieldnames = [
                "dataset_id",
                "method_name",
                "total_states",
                "duration_seconds",
                "smoothed_path_length_meters",
                "raw_path_length_meters",
                "closed_loop_evaluated",
                "endpoint_drift_meters",
                "endpoint_drift_pct",
                "drift_per_meter",
                "early_drift_5s_meters",
                "early_drift_10s_meters",
                "early_drift_20s_meters",
                "marker_ref_samples_count",
                "marker_ref_rmse_meters",
                "marker_ref_mean_meters",
                "marker_ref_max_meters",
                "marker_ref_evaluation_mode",
                "mean_position_jump_per_update_m",
                "max_position_jump_per_update_m",
                "loop_closure_events_count",
                "mean_loop_position_residual_meters",
                "mean_loop_orientation_residual_deg",
                "max_loop_position_residual_meters",
                "ate_rmse_se3_meters",
                "ate_rmse_sim3_scale_aligned_meters",
                "rpe_translation_rmse_meters",
                "runtime_seconds",
                "realtime_factor",
            ]
            writer = csv.DictWriter(cf, fieldnames=fieldnames)
            writer.writeheader()
            for m in result.methods_evaluated:
                writer.writerow({
                    "dataset_id": result.dataset_id,
                    "method_name": m.method_name,
                    "total_states": m.total_states,
                    "duration_seconds": m.duration_seconds,
                    "smoothed_path_length_meters": m.smoothed_path_length_meters if m.smoothed_path_length_meters is not None else m.path_length_meters,
                    "raw_path_length_meters": m.raw_path_length_meters,
                    "closed_loop_evaluated": m.closed_loop_evaluated,
                    "endpoint_drift_meters": m.endpoint_drift_meters,
                    "endpoint_drift_pct": m.endpoint_drift_pct,
                    "drift_per_meter": m.drift_per_meter,
                    "early_drift_5s_meters": m.early_drift_5s_meters,
                    "early_drift_10s_meters": m.early_drift_10s_meters,
                    "early_drift_20s_meters": m.early_drift_20s_meters,
                    "marker_ref_samples_count": m.marker_ref_samples_count,
                    "marker_ref_rmse_meters": m.marker_ref_rmse_meters,
                    "marker_ref_mean_meters": m.marker_ref_mean_meters,
                    "marker_ref_max_meters": m.marker_ref_max_meters,
                    "marker_ref_evaluation_mode": m.marker_ref_evaluation_mode,
                    "mean_position_jump_per_update_m": m.mean_position_jump_per_update_m,
                    "max_position_jump_per_update_m": m.max_position_jump_per_update_m,
                    "loop_closure_events_count": m.loop_closure_events_count,
                    "mean_loop_position_residual_meters": m.mean_loop_position_residual_meters,
                    "mean_loop_orientation_residual_deg": m.mean_loop_orientation_residual_deg,
                    "max_loop_position_residual_meters": m.max_loop_position_residual_meters,
                    "ate_rmse_se3_meters": m.ate_rmse_se3_meters,
                    "ate_rmse_sim3_scale_aligned_meters": m.ate_rmse_sim3_scale_aligned_meters,
                    "rpe_translation_rmse_meters": m.rpe_translation_rmse_meters,
                    "runtime_seconds": m.runtime_seconds,
                    "realtime_factor": m.realtime_factor,
                })

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result.model_dump(), f, indent=2)
        return json_path

    def load_evaluation_result(self, dataset_id: str) -> DatasetEvaluationResult:
        """Loads persisted evaluation_result.json without running any benchmark computation."""
        ds_dir = self._get_dataset_dir(dataset_id)
        file_path = ds_dir / "evaluation_result.json"
        if not file_path.is_file():
            raise FileNotFoundError(f"Saved evaluation result not found at '{file_path}'.")
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return DatasetEvaluationResult(**data)

    @staticmethod
    def smooth_trajectory(positions: np.ndarray, window_size: int = 5) -> np.ndarray:
        """
        Applies a centered moving-average filter across 3D coordinates with linear trend extrapolation padding.
        Eliminates high-frequency sensor jitter while preserving steady trajectory length and boundary endpoints.
        """
        if len(positions) <= window_size or window_size <= 1:
            return positions.copy()
        pad_w = window_size // 2
        kernel = np.ones(window_size, dtype=np.float64) / window_size
        smoothed = np.empty_like(positions, dtype=np.float64)

        # Estimate boundary velocity steps
        v_start = positions[1] - positions[0]
        v_end = positions[-1] - positions[-2]

        # Linear trend extrapolation padding
        left_pad = positions[0] - np.outer(np.arange(pad_w, 0, -1), v_start)
        right_pad = positions[-1] + np.outer(np.arange(1, pad_w + 1), v_end)
        padded = np.vstack([left_pad, positions, right_pad])

        for ax in range(3):
            smoothed[:, ax] = np.convolve(padded[:, ax], kernel, mode="valid")
        return smoothed

    @staticmethod
    def compute_umeyama_alignment(
        P_est: np.ndarray,
        P_gt: np.ndarray,
        with_scale: bool = False,
    ) -> Dict[str, Any]:
        """
        Computes rigid SE(3) (with_scale=False) or Sim(3) (with_scale=True) Umeyama alignment.
        Minimizes sum_i || P_gt[i] - (s * R * P_est[i] + t) ||^2.
        """
        assert P_est.shape == P_gt.shape, "Estimated and ground truth point sets must have identical dimensions."
        N, dim = P_est.shape
        assert dim == 3, "Points must be 3-dimensional."

        if N < 3:
            return {
                "R": np.eye(3),
                "t": np.zeros(3),
                "scale": 1.0,
                "ate_rmse": 0.0,
                "ate_mean": 0.0,
                "ate_median": 0.0,
            }

        mu_est = np.mean(P_est, axis=0)
        mu_gt = np.mean(P_gt, axis=0)

        X = P_est - mu_est
        Y = P_gt - mu_gt

        var_X = float(np.mean(np.sum(X ** 2, axis=1)))
        if var_X < 1e-12:
            var_X = 1e-12

        cov = (Y.T @ X) / N
        U, S, Vt = np.linalg.svd(cov)
        V = Vt.T

        # Reflection correction for SO(3)
        det = np.linalg.det(U @ V.T)
        S_diag = np.array([1.0, 1.0, 1.0 if det > 0 else -1.0])

        R = U @ np.diag(S_diag) @ V.T
        scale = float(np.sum(S * S_diag) / var_X) if with_scale else 1.0
        t = mu_gt - scale * (R @ mu_est)

        P_aligned = (scale * (R @ P_est.T)).T + t
        errors = np.linalg.norm(P_gt - P_aligned, axis=1)

        rmse = float(np.sqrt(np.mean(errors ** 2)))
        mean_err = float(np.mean(errors))
        median_err = float(np.median(errors))

        return {
            "R": R,
            "t": t,
            "scale": scale,
            "P_aligned": P_aligned,
            "ate_rmse": round(rmse, 4),
            "ate_mean": round(mean_err, 4),
            "ate_median": round(median_err, 4),
            "errors": errors,
        }

    @staticmethod
    def compute_rpe(P_est: np.ndarray, P_gt: np.ndarray, delta: int = 1) -> Dict[str, float]:
        """Computes Relative Pose Error (RPE) translation RMSE over step delta."""
        if len(P_est) <= delta or len(P_est) != len(P_gt):
            return {"rpe_translation_rmse": 0.0}
        d_est = P_est[delta:] - P_est[:-delta]
        d_gt = P_gt[delta:] - P_gt[:-delta]
        rpe_err = np.linalg.norm(d_gt - d_est, axis=1)
        rmse = float(np.sqrt(np.mean(rpe_err ** 2)))
        return {"rpe_translation_rmse": round(rmse, 4)}

    @classmethod
    def compute_path_metrics(
        cls,
        positions: np.ndarray,
        closed_loop: bool = False,
        window_size: int = 5,
    ) -> Dict[str, Optional[float]]:
        """
        Calculates both raw and smoothed trajectory path length (window_size=5),
        and reports endpoint drift when the trajectory is evaluated as a closed loop.
        """
        if len(positions) < 2:
            return {
                "path_length": 0.0,
                "raw_path_length": 0.0,
                "endpoint_drift": None if not closed_loop else 0.0,
                "endpoint_drift_pct": None if not closed_loop else 0.0,
                "drift_per_meter": None if not closed_loop else 0.0,
            }

        raw_diffs = np.diff(positions, axis=0)
        raw_path_length = float(np.sum(np.linalg.norm(raw_diffs, axis=1)))

        smoothed_pos = cls.smooth_trajectory(positions, window_size=window_size)
        diffs = np.diff(smoothed_pos, axis=0)
        segment_lengths = np.linalg.norm(diffs, axis=1)
        path_length = float(np.sum(segment_lengths))

        if closed_loop:
            endpoint_drift = float(np.linalg.norm(positions[-1] - positions[0]))
            drift_pct = (endpoint_drift / max(path_length, 1e-5)) * 100.0
            drift_per_m = endpoint_drift / max(path_length, 1e-5)
            return {
                "path_length": round(path_length, 4),
                "raw_path_length": round(raw_path_length, 4),
                "endpoint_drift": round(endpoint_drift, 4),
                "endpoint_drift_pct": round(drift_pct, 2),
                "drift_per_meter": round(drift_per_m, 4),
            }
        else:
            return {
                "path_length": round(path_length, 4),
                "raw_path_length": round(raw_path_length, 4),
                "endpoint_drift": None,
                "endpoint_drift_pct": None,
                "drift_per_meter": None,
            }

    @staticmethod
    def compute_marker_reference_metrics(
        mapping_res: Optional[RoomMapResult],
        sim_t0_ns: Optional[int],
        ts: np.ndarray,
        pts: np.ndarray,
        quats_wxyz: Optional[List[List[float]]],
        R_cb: np.ndarray,
        t_cb: np.ndarray,
        align_mode: str = "DIRECT",
        holdout_stride: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Evaluates position error against visual map PnP camera poses at visible marker frames."""
        empty = {
            "samples_count": None,
            "rmse": None,
            "mean": None,
            "max": None,
            "mode": None,
            "err_5s": None,
            "err_10s": None,
            "err_20s": None,
            "ref_times": None,
            "all_errors": None,
            "skip_reason": "Skipped: visual ArUco map PnP trajectory unavailable.",
        }
        if mapping_res is None or not mapping_res.trajectory or sim_t0_ns is None or len(ts) < 2:
            return empty

        ref_ts_all = np.array([(pt.timestamp_nanos - sim_t0_ns) / 1e9 for pt in mapping_res.trajectory], dtype=np.float64)
        ref_pts_all = np.array([pt.position_world for pt in mapping_res.trajectory], dtype=np.float64)

        in_range = (ref_ts_all >= ts[0] - 0.1) & (ref_ts_all <= ts[-1] + 0.1)
        if np.sum(in_range) < 3:
            empty["skip_reason"] = "Skipped: fewer than 3 visible-marker frames overlap trajectory timestamps."
            return empty

        ref_ts = ref_ts_all[in_range]
        ref_pts = ref_pts_all[in_range]
        orig_indices = np.where(in_range)[0]

        pts_cam = pts.copy()
        if quats_wxyz is not None and len(quats_wxyz) == len(pts) and float(np.linalg.norm(t_cb)) > 1e-8:
            offset_cam_in_body = R_cb.T @ t_cb
            for i, qw in enumerate(quats_wxyz):
                R_wb_i = R_sci.from_quat([qw[1], qw[2], qw[3], qw[0]]).as_matrix()
                pts_cam[i] = pts[i] - R_wb_i @ offset_cam_in_body

        if align_mode == "CAUSAL_INIT" and quats_wxyz is not None and len(quats_wxyz) == len(pts):
            first_ref_pt = mapping_res.trajectory[int(orig_indices[0])]
            q_ref0 = first_ref_pt.orientation_quat_wxyz
            R_wc0 = R_sci.from_quat([q_ref0[1], q_ref0[2], q_ref0[3], q_ref0[0]]).as_matrix()
            p_wc0 = np.array(first_ref_pt.position_world, dtype=np.float64)

            idx0 = int(np.argmin(np.abs(ts - ref_ts[0])))
            qb0 = quats_wxyz[idx0]
            R_enu_b0 = R_sci.from_quat([qb0[1], qb0[2], qb0[3], qb0[0]]).as_matrix()
            R_align = (R_wc0 @ R_cb) @ R_enu_b0.T
            pts_eval = (R_align @ (pts_cam - pts_cam[idx0]).T).T + p_wc0
            mode_label = "CAUSAL_INIT_ALIGNED"
        else:
            pts_eval = pts_cam
            mode_label = f"HOLDOUT_STRIDE_{holdout_stride}" if holdout_stride and holdout_stride > 1 else "IN_SAMPLE_DIRECT"

        est_at_ref = np.column_stack([np.interp(ref_ts, ts, pts_eval[:, d]) for d in range(3)])
        all_errs = np.linalg.norm(est_at_ref - ref_pts, axis=1)

        if holdout_stride and holdout_stride > 1:
            hold_mask = (orig_indices % holdout_stride) != 0
            eval_errs = all_errs[hold_mask] if np.any(hold_mask) else all_errs
        else:
            eval_errs = all_errs

        def _err_at_horizon(target_s: float) -> Optional[float]:
            if ts[-1] + 0.25 < target_s:
                return None
            k = int(np.argmin(np.abs(ref_ts - target_s)))
            if abs(ref_ts[k] - target_s) > 2.0:
                return None
            return round(float(all_errs[k]), 4)

        return {
            "samples_count": int(len(eval_errs)),
            "rmse": round(float(np.sqrt(np.mean(eval_errs ** 2))), 4),
            "mean": round(float(np.mean(eval_errs)), 4),
            "max": round(float(np.max(eval_errs)), 4),
            "mode": mode_label,
            "err_5s": _err_at_horizon(5.0),
            "err_10s": _err_at_horizon(10.0),
            "err_20s": _err_at_horizon(20.0),
            "ref_times": [round(float(x), 3) for x in ref_ts],
            "all_errors": [round(float(max(1e-4, e)), 4) for e in all_errs],
            "skip_reason": None,
        }

    @staticmethod
    def compute_loop_closure_from_innovations(
        marker_innovations: list[Any],
    ) -> Dict[str, Any]:
        """
        Evaluates real loop-closure residuals from pre-update innovations on re-observed landmarks (gap >= 2.0s).
        Zero fabricated numbers: returns None when no loop-closure events occurred.
        """
        loop_candidates = [
            m for m in marker_innovations
            if getattr(m, "is_loop_closure_candidate", False)
        ]
        if not loop_candidates:
            return {
                "loop_closure_events_count": 0,
                "mean_loop_position_residual_meters": None,
                "mean_loop_orientation_residual_deg": None,
                "max_loop_position_residual_meters": None,
            }

        pos_residuals = [m.pre_update_pos_residual_m for m in loop_candidates]
        rot_residuals = [m.pre_update_rot_residual_deg for m in loop_candidates]

        return {
            "loop_closure_events_count": len(loop_candidates),
            "mean_loop_position_residual_meters": round(float(np.mean(pos_residuals)), 4),
            "mean_loop_orientation_residual_deg": round(float(np.mean(rot_residuals)), 2),
            "max_loop_position_residual_meters": round(float(np.max(pos_residuals)), 4),
        }

    @classmethod
    def parse_ground_truth(
        cls,
        csv_path_or_content: Union[str, Path],
        gt_type: Optional[str] = None
    ) -> Optional[ParsedGroundTruth]:
        """Parses ground truth from CSV file path or raw string content into structured ground truth."""
        lines: list[str] = []
        is_path = False
        try:
            if isinstance(csv_path_or_content, Path) or (
                isinstance(csv_path_or_content, str)
                and "\n" not in csv_path_or_content
                and Path(csv_path_or_content).exists()
            ):
                is_path = True
                p = Path(csv_path_or_content)
                if not p.exists():
                    return None
                with open(p, "r", encoding="utf-8") as f:
                    lines = [line.strip() for line in f if line.strip()]
        except Exception:
            is_path = False

        if not is_path:
            lines = [line.strip() for line in str(csv_path_or_content).splitlines() if line.strip()]

        if not lines:
            return None

        data_rows: list[list[str]] = []
        header: Optional[list[str]] = None
        for line in lines:
            if line.startswith("#"):
                clean_comment = line.lstrip("#").strip()
                if header is None and any(c.isalpha() for c in clean_comment):
                    header = [p.strip().lower() for p in clean_comment.split(",") if p.strip()]
                continue
            parts = [p.strip() for p in line.split(",") if p.strip()]
            if not parts:
                continue
            if header is None and any(p.isalpha() for p in parts):
                header = [p.lower() for p in parts]
                continue
            data_rows.append(parts)

        if not data_rows:
            return None

        detected_type = gt_type.lower() if gt_type else None
        if detected_type is None and header:
            h_str = " ".join(header)
            if "landmark" in h_str or "marker" in h_str:
                detected_type = "landmarks"
            elif "waypoint" in h_str:
                detected_type = "waypoints"
            elif "t" in h_str or "time" in h_str:
                detected_type = "trajectory"

        if detected_type is None:
            first = data_rows[0]
            try:
                float(first[0])
                first_is_num = True
            except ValueError:
                first_is_num = False

            if not first_is_num:
                detected_type = "waypoints"
            elif len(first) == 5:
                detected_type = "waypoints"
            elif len(first) == 4 and first[0].isdigit():
                detected_type = "landmarks"
            else:
                detected_type = "trajectory"

        if detected_type == "landmarks":
            landmarks_dict: Dict[int, np.ndarray] = {}
            for r in data_rows:
                try:
                    m_id = int(r[0])
                    coords = [float(r[1]), float(r[2]), float(r[3])]
                    landmarks_dict[m_id] = np.array(coords, dtype=np.float64)
                except (ValueError, IndexError):
                    continue
            return ParsedGroundTruth(
                gt_type="landmarks",
                landmarks=landmarks_dict,
                alignment_stated="Identity alignment in Marker 0 world frame (origin T_wm0 = I)",
                notes=f"Parsed {len(landmarks_dict)} tape-measured landmark positions in Marker 0 frame.",
            )

        elif detected_type == "waypoints":
            waypoints_list: list[dict] = []
            for idx, r in enumerate(data_rows):
                try:
                    wp_id = r[0]
                    coords = np.array([float(r[1]), float(r[2]), float(r[3])], dtype=np.float64)
                    t_sec = float(r[4]) if len(r) >= 5 and r[4].strip() else None
                    waypoints_list.append({"id": str(wp_id), "pos": coords, "t_sec": t_sec})
                except (ValueError, IndexError):
                    continue
            has_explicit_t = any(w["t_sec"] is not None for w in waypoints_list)
            return ParsedGroundTruth(
                gt_type="waypoints",
                waypoints=waypoints_list,
                alignment_stated="Timestamp-interpolated floor waypoints (automatic stop detection or explicit t_sec)",
                notes=f"Parsed {len(waypoints_list)} floor waypoints ({'with explicit timestamps' if has_explicit_t else 'timestamps omitted; auto stop detection active'}).",
            )

        else:  # trajectory
            pts: list[list[float]] = []
            ts: list[float] = []
            for r in data_rows:
                try:
                    vals = [float(v) for v in r]
                    if len(vals) >= 4:
                        ts.append(vals[0])
                        pts.append([vals[1], vals[2], vals[3]])
                    elif len(vals) == 3:
                        pts.append([vals[0], vals[1], vals[2]])
                except ValueError:
                    continue
            return ParsedGroundTruth(
                gt_type="trajectory",
                trajectory_points=np.array(pts, dtype=np.float64) if pts else None,
                trajectory_timestamps=np.array(ts, dtype=np.float64) if ts else None,
                alignment_stated="Umeyama SE(3) rigid rotation/translation alignment",
                notes=f"Parsed {len(pts)} trajectory ground truth points.",
            )

    @classmethod
    def load_ground_truth_csv(
        cls,
        csv_path: Path,
    ) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
        """Loads ground truth trajectory points and optional timestamps (backward compatibility)."""
        parsed = cls.parse_ground_truth(csv_path, gt_type="trajectory")
        if parsed and parsed.trajectory_points is not None and len(parsed.trajectory_points) >= 2:
            return parsed.trajectory_points, parsed.trajectory_timestamps
        return None

    @staticmethod
    def detect_stationary_intervals_from_data(
        acc_t: np.ndarray,
        acc_val: np.ndarray,
        gyr_t: np.ndarray,
        gyr_val: np.ndarray,
        marker_trajectory: Optional[List[Any]] = None,
        min_duration_sec: float = 1.5,
        acc_var_thresh: float = 0.05,
        gyr_var_thresh: float = 0.015,
        pos_motion_thresh: float = 0.08,
    ) -> List[DetectedStopInfo]:
        """
        Detects stationary intervals (>= min_duration_sec) in a run based on:
        - Low acceleration norm variance (< acc_var_thresh)
        - Low angular velocity variance (< gyr_var_thresh)
        - No motion in marker poses (< pos_motion_thresh displacement within the interval)
        """
        if len(acc_t) < 10 or len(gyr_t) < 10:
            return []

        t_min = max(float(acc_t[0]), float(gyr_t[0]))
        t_max = min(float(acc_t[-1]), float(gyr_t[-1]))
        if t_max - t_min < min_duration_sec:
            return []

        window_half = 0.5  # 1.0s sliding evaluation window
        dt_step = 0.1
        t_grid = np.arange(t_min + window_half, t_max - window_half, dt_step)
        if len(t_grid) == 0:
            return []

        # Extract marker poses into array (t, x, y, z) if provided
        marker_pts_t = None
        marker_pts_pos = None
        if marker_trajectory and len(marker_trajectory) > 0:
            m_ts = []
            m_pos = []
            t0_raw = getattr(marker_trajectory[0], "timestamp_nanos", 0)
            for pt in marker_trajectory:
                ts_raw = getattr(pt, "timestamp_nanos", None)
                if ts_raw is not None:
                    t_sec = (ts_raw - t0_raw) * 1e-9
                    m_ts.append(t_sec)
                    m_pos.append(pt.position_world)
            if len(m_ts) >= 2:
                marker_pts_t = np.array(m_ts, dtype=np.float64)
                marker_pts_pos = np.array(m_pos, dtype=np.float64)

        stat_mask = np.zeros(len(t_grid), dtype=bool)
        acc_vars = np.zeros(len(t_grid), dtype=np.float64)
        gyr_vars = np.zeros(len(t_grid), dtype=np.float64)
        pos_stds = np.full(len(t_grid), np.nan, dtype=np.float64)

        acc_norms = np.linalg.norm(acc_val, axis=1)

        for i, t in enumerate(t_grid):
            m_acc = (acc_t >= t - window_half) & (acc_t <= t + window_half)
            m_gyr = (gyr_t >= t - window_half) & (gyr_t <= t + window_half)

            if np.sum(m_acc) < 5 or np.sum(m_gyr) < 5:
                continue

            a_var = float(np.var(acc_norms[m_acc]))
            g_var = float(np.sum(np.var(gyr_val[m_gyr], axis=0)))
            acc_vars[i] = a_var
            gyr_vars[i] = g_var

            is_stat = (a_var < acc_var_thresh) and (g_var < gyr_var_thresh)

            if is_stat and marker_pts_t is not None and len(marker_pts_t) > 0:
                m_win = (marker_pts_t >= t - window_half) & (marker_pts_t <= t + window_half)
                if np.sum(m_win) >= 2:
                    pts_win = marker_pts_pos[m_win]
                    max_disp = float(np.max(np.linalg.norm(pts_win - np.mean(pts_win, axis=0), axis=1)))
                    pos_std = float(np.mean(np.std(pts_win, axis=0)))
                    pos_stds[i] = pos_std
                    if max_disp > pos_motion_thresh:
                        is_stat = False

            stat_mask[i] = is_stat

        # Group contiguous True segments
        raw_intervals: List[Tuple[float, float, List[int]]] = []
        in_segment = False
        seg_start_idx = 0

        for i in range(len(stat_mask)):
            if stat_mask[i] and not in_segment:
                in_segment = True
                seg_start_idx = i
            elif not stat_mask[i] and in_segment:
                in_segment = False
                raw_intervals.append((
                    t_grid[seg_start_idx] - window_half,
                    t_grid[i - 1] + window_half,
                    list(range(seg_start_idx, i))
                ))
        if in_segment:
            raw_intervals.append((
                t_grid[seg_start_idx] - window_half,
                t_grid[-1] + window_half,
                list(range(seg_start_idx, len(stat_mask)))
            ))

        # Bridge small gaps (< 0.4s) between adjacent intervals
        merged_intervals: List[Tuple[float, float, List[int]]] = []
        for interval in raw_intervals:
            if not merged_intervals:
                merged_intervals.append(interval)
            else:
                prev_start, prev_end, prev_indices = merged_intervals[-1]
                curr_start, curr_end, curr_indices = interval
                if curr_start - prev_end <= 0.4:
                    merged_intervals[-1] = (prev_start, curr_end, prev_indices + curr_indices)
                else:
                    merged_intervals.append(interval)

        # Filter by minimum duration (>= min_duration_sec)
        detected_stops: List[DetectedStopInfo] = []
        stop_counter = 0

        for start_sec, end_sec, indices in merged_intervals:
            duration = end_sec - start_sec
            if duration >= min_duration_sec:
                mean_a_var = float(np.mean(acc_vars[indices])) if indices else 0.0
                mean_g_var = float(np.mean(gyr_vars[indices])) if indices else 0.0
                valid_stds = pos_stds[indices][~np.isnan(pos_stds[indices])]
                pos_std_val = float(np.mean(valid_stds)) if len(valid_stds) > 0 else None

                detected_stops.append(DetectedStopInfo(
                    stop_index=stop_counter,
                    t_start_sec=round(float(start_sec), 3),
                    t_end_sec=round(float(end_sec), 3),
                    t_center_sec=round(float((start_sec + end_sec) / 2.0), 3),
                    duration_sec=round(float(duration), 3),
                    accel_variance=round(mean_a_var, 6),
                    gyro_variance=round(mean_g_var, 6),
                    position_std_m=round(pos_std_val, 4) if pos_std_val is not None else None,
                ))
                stop_counter += 1

        return detected_stops

    def detect_stationary_intervals(
        self,
        dataset_id: str,
        mapping_res: Optional[RoomMapResult] = None
    ) -> List[DetectedStopInfo]:
        """Detects stationary intervals in a dataset using synchronized IMU and marker trajectory."""
        try:
            acc_data, gyr_data, _ = imu_service.load_imu_raw(dataset_id)
            t0 = min(acc_data[0, 0], gyr_data[0, 0])
            acc_t = (acc_data[:, 0] - t0) * 1e-9
            gyr_t = (gyr_data[:, 0] - t0) * 1e-9
            acc_val = acc_data[:, 1:4]
            gyr_val = gyr_data[:, 1:4]
            marker_traj = mapping_res.trajectory if mapping_res else None
            return self.detect_stationary_intervals_from_data(
                acc_t=acc_t,
                acc_val=acc_val,
                gyr_t=gyr_t,
                gyr_val=gyr_val,
                marker_trajectory=marker_traj,
            )
        except Exception:
            return []

    @staticmethod
    def match_waypoints_to_stops(
        waypoints: List[Dict[str, Any]],
        detected_stops: List[DetectedStopInfo],
    ) -> Tuple[List[WaypointStopMatch], List[str]]:
        """
        Matches waypoints to detected stationary stops:
        - If waypoint specifies t_sec: uses that timestamp, checks for corresponding detected stop.
        - If waypoint omits t_sec (t_sec is None): matches in sequential chronological order to detected stops.
        Returns:
            matches: List of WaypointStopMatch
            warnings: List of warning messages (e.g. if len(detected_stops) != len(waypoints))
        """
        matches: List[WaypointStopMatch] = []
        warnings: List[str] = []

        n_wp = len(waypoints)
        n_stops = len(detected_stops)

        if n_wp != n_stops:
            warnings.append(
                f"Stop count mismatch: detected {n_stops} stationary interval(s) (>= 1.5s), "
                f"but waypoint ground truth defines {n_wp} waypoint(s). "
                f"Check whether the user stopped at every waypoint or if non-waypoint pauses occurred."
            )

        for i, wp in enumerate(waypoints):
            wp_id = str(wp["id"])
            pos = [round(float(c), 4) for c in wp["pos"]]
            specified_t = wp.get("t_sec")

            if specified_t is not None:
                matched_stop = None
                for st in detected_stops:
                    if st.t_start_sec - 0.5 <= specified_t <= st.t_end_sec + 0.5:
                        matched_stop = st
                        break

                wp["effective_t_sec"] = float(specified_t)
                matches.append(WaypointStopMatch(
                    waypoint_id=wp_id,
                    waypoint_coords=pos,
                    stop_index=matched_stop.stop_index if matched_stop else None,
                    t_sec=round(float(specified_t), 3),
                    stop_t_start_sec=matched_stop.t_start_sec if matched_stop else None,
                    stop_t_end_sec=matched_stop.t_end_sec if matched_stop else None,
                    timing_source="CSV_SPECIFIED",
                    matched=True,
                ))
            else:
                if i < n_stops:
                    st = detected_stops[i]
                    wp["effective_t_sec"] = float(st.t_center_sec)
                    matches.append(WaypointStopMatch(
                        waypoint_id=wp_id,
                        waypoint_coords=pos,
                        stop_index=st.stop_index,
                        t_sec=st.t_center_sec,
                        stop_t_start_sec=st.t_start_sec,
                        stop_t_end_sec=st.t_end_sec,
                        timing_source="AUTO_DETECTED_STOP",
                        matched=True,
                    ))
                else:
                    wp["effective_t_sec"] = None
                    matches.append(WaypointStopMatch(
                        waypoint_id=wp_id,
                        waypoint_coords=pos,
                        stop_index=None,
                        t_sec=None,
                        stop_t_start_sec=None,
                        stop_t_end_sec=None,
                        timing_source="UNMATCHED",
                        matched=False,
                    ))

        return matches, warnings

    def evaluate_ground_truth_for_method(
        self,
        method_name: str,
        pts: np.ndarray,
        ts: Optional[np.ndarray],
        gt: Optional[ParsedGroundTruth],
        mapping_res: Optional[RoomMapResult],
    ) -> dict:
        """Evaluates ground truth errors without requiring equal lengths (using timestamp or arc interpolation)."""
        res = {
            "ate_rmse_se3": None,
            "ate_mean_se3": None,
            "ate_median_se3": None,
            "ate_rmse_sim3": None,
            "rpe_trans": None,
            "errors": None,
            "landmark_rmse": None,
            "landmark_errors": None,
            "waypoint_rmse": None,
            "waypoint_errors": None,
        }
        if gt is None:
            return res

        # 1. Continuous Trajectory Evaluation with Timestamp/Arc-Length Interpolation
        if gt.gt_type == "trajectory" and gt.trajectory_points is not None and len(gt.trajectory_points) >= 3:
            gt_pts = gt.trajectory_points
            gt_ts = gt.trajectory_timestamps

            eval_est_pts = None
            eval_gt_pts = None

            if gt_ts is not None and ts is not None and len(ts) >= 2 and len(gt_ts) >= 2:
                t_min = max(float(ts[0]), float(gt_ts[0]))
                t_max = min(float(ts[-1]), float(gt_ts[-1]))
                if t_max > t_min:
                    mask = (gt_ts >= t_min) & (gt_ts <= t_max)
                    if np.sum(mask) >= 3:
                        eval_gt_pts = gt_pts[mask]
                        eval_gt_ts = gt_ts[mask]
                        eval_est_pts = np.column_stack([
                            np.interp(eval_gt_ts, ts, pts[:, i]) for i in range(3)
                        ])

            if eval_est_pts is None and len(pts) >= 2 and len(gt_pts) >= 2:
                # Arc-length parametric resampling
                diff_gt = np.diff(gt_pts, axis=0)
                s_gt = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diff_gt, axis=1))])
                s_gt_norm = s_gt / max(s_gt[-1], 1e-6)

                diff_est = np.diff(pts, axis=0)
                s_est = np.concatenate([[0.0], np.cumsum(np.linalg.norm(diff_est, axis=1))])
                s_est_norm = s_est / max(s_est[-1], 1e-6)

                eval_est_pts = np.column_stack([
                    np.interp(s_gt_norm, s_est_norm, pts[:, i]) for i in range(3)
                ])
                eval_gt_pts = gt_pts

            if eval_est_pts is not None and eval_gt_pts is not None and len(eval_est_pts) >= 3:
                um_se3 = self.compute_umeyama_alignment(eval_est_pts, eval_gt_pts, with_scale=False)
                um_sim3 = self.compute_umeyama_alignment(eval_est_pts, eval_gt_pts, with_scale=True)
                rpe = self.compute_rpe(um_se3["P_aligned"], eval_gt_pts, delta=1)
                res["ate_rmse_se3"] = um_se3["ate_rmse"]
                res["ate_mean_se3"] = um_se3["ate_mean"]
                res["ate_median_se3"] = um_se3["ate_median"]
                res["ate_rmse_sim3"] = um_sim3["ate_rmse"]
                res["rpe_trans"] = rpe["rpe_translation_rmse"]
                res["errors"] = [round(float(e), 4) for e in um_se3["errors"]]

        # 2. Discrete Floor Waypoints Evaluation
        if gt.gt_type == "waypoints" and gt.waypoints and len(gt.waypoints) > 0:
            wp_errs: dict[str, float] = {}
            for wp in gt.waypoints:
                t_w = wp.get("effective_t_sec", wp.get("t_sec"))
                if t_w is not None and ts is not None and len(ts) >= 2 and float(ts[0]) <= float(t_w) <= float(ts[-1]):
                    p_w_est = np.array([np.interp(float(t_w), ts, pts[:, i]) for i in range(3)])
                    err = float(np.linalg.norm(p_w_est - wp["pos"]))
                else:
                    err = float(np.min(np.linalg.norm(pts - wp["pos"], axis=1)))
                wp_errs[wp["id"]] = round(err, 4)
            res["waypoint_errors"] = wp_errs
            res["waypoint_rmse"] = round(float(np.sqrt(np.mean([e**2 for e in wp_errs.values()]))), 4)

        # 3. Mapped Landmark Positions Evaluation (against tape measurements in Marker 0 frame)
        if gt.gt_type == "landmarks" and gt.landmarks and mapping_res and mapping_res.landmarks:
            lm_errs: dict[str, float] = {}
            for lm in mapping_res.landmarks:
                if lm.marker_id in gt.landmarks:
                    p_gt = gt.landmarks[lm.marker_id]
                    p_est = np.array(lm.position_world, dtype=np.float64)
                    err = float(np.linalg.norm(p_est - p_gt))
                    lm_errs[f"marker_{lm.marker_id}"] = round(err, 4)
            if lm_errs:
                res["landmark_errors"] = lm_errs
                res["landmark_rmse"] = round(float(np.sqrt(np.mean([e**2 for e in lm_errs.values()]))), 4)

        return res

    def evaluate_dataset(
        self,
        req: EvaluationRequest,
        progress_callback: Optional[Callable[[int, str, str], None]] = None,
    ) -> DatasetEvaluationResult:
        """Runs comparative benchmark across estimation pipelines and produces quantitative metrics."""
        if progress_callback:
            progress_callback(5, "INIT", f"Loading dataset metadata for {req.dataset_id}...")
        ds_id = req.dataset_id
        ds_dir = self._get_dataset_dir(ds_id)
        img_csv = ds_dir / "images.csv"
        total_frames = 0
        if img_csv.exists():
            with open(img_csv, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                total_frames = sum(1 for _ in reader)

        # Build or load room map (reusing saved room_map.json if present)
        try:
            has_saved_map = (ds_dir / "room_map.json").is_file()
            if progress_callback:
                progress_callback(
                    10,
                    "ROOM_MAP",
                    "Loading saved room map..." if has_saved_map else "Building room map for benchmark...",
                )

            def _map_prog(pct: int, stage: str, msg: str) -> None:
                if progress_callback:
                    progress_callback(10 + int((pct / 100.0) * 25), f"MAP_{stage}", msg)

            mapping_res = room_mapping_service.build_room_map(
                MappingRequest(dataset_id=ds_id, use_saved_map=has_saved_map),
                progress_callback=_map_prog if progress_callback and not has_saved_map else None,
            )
            frames_with_markers = mapping_res.frames_with_detections
            if total_frames == 0:
                total_frames = mapping_res.total_frames_processed
        except Exception:
            mapping_res = None
            frames_with_markers = 0

        det_rate = (frames_with_markers / max(1, total_frames)) * 100.0

        # Parse ground truth from CSV file, raw string content, or position array
        parsed_gt: Optional[ParsedGroundTruth] = None
        if req.ground_truth_content:
            parsed_gt = self.parse_ground_truth(req.ground_truth_content, gt_type=req.ground_truth_type)
        elif req.ground_truth_csv_path:
            parsed_gt = self.parse_ground_truth(Path(req.ground_truth_csv_path), gt_type=req.ground_truth_type)
        elif req.ground_truth_positions and len(req.ground_truth_positions) > 0:
            parsed_gt = ParsedGroundTruth(
                gt_type="trajectory",
                trajectory_points=np.array(req.ground_truth_positions, dtype=np.float64),
                alignment_stated="Umeyama SE(3) rigid rotation/translation alignment",
                notes=f"Provided {len(req.ground_truth_positions)} trajectory points.",
            )

        gt_available = parsed_gt is not None
        gt_note = parsed_gt.notes if parsed_gt else "Ground truth not provided. Evaluated using intrinsic geometric path and loop consistency."

        notes: List[str] = [
            f"Evaluated on dataset '{ds_id}' with {total_frames} total frames.",
            f"ArUco marker detection rate: {det_rate:.1f}% ({frames_with_markers}/{total_frames} frames).",
            f"Closed-loop evaluation: {req.closed_loop} (endpoint drift reported as null if open-loop).",
        ]
        if parsed_gt:
            notes.append(f"Ground Truth Type: '{parsed_gt.gt_type.upper()}' ({parsed_gt.alignment_stated}).")

        # Automatic stationary stop detection and waypoint matching
        detected_stops = self.detect_stationary_intervals(ds_id, mapping_res=mapping_res)
        waypoint_matches: Optional[List[WaypointStopMatch]] = None
        eval_warnings: List[str] = []

        if detected_stops:
            notes.append(f"Detected {len(detected_stops)} stationary interval(s) (>= 1.5s duration) via IMU variance and marker pose stability.")

        if parsed_gt and parsed_gt.gt_type == "waypoints" and parsed_gt.waypoints:
            matches, wp_warns = self.match_waypoints_to_stops(parsed_gt.waypoints, detected_stops)
            waypoint_matches = matches
            eval_warnings.extend(wp_warns)
            notes.extend(wp_warns)

        methods_metrics: List[TrajectoryEvaluationMetrics] = []
        trajectories_overlay: Dict[str, list[list[float]]] = {}
        error_vs_time: Dict[str, list[float]] = {}
        marker_ref_error_vs_time: Dict[str, list[float]] = {}
        marker_ref_error_times_sec: Optional[list[float]] = None
        landmark_summary: Optional[dict[str, float]] = None
        waypoint_summary: Optional[dict[str, float]] = None

        sim_t0_ns: Optional[int] = None
        try:
            acc_raw, gyr_raw, _ = imu_service.load_imu_raw(ds_id)
            if len(acc_raw) > 0 and len(gyr_raw) > 0:
                sim_t0_ns = max(int(acc_raw[0, 0]), int(gyr_raw[0, 0]))
        except Exception:
            sim_t0_ns = None

        from backend.app.services.es_ekf_service import _extrinsic_cache as ekf_extrinsic_cache
        ext_entry = ekf_extrinsic_cache.get(ds_id)
        R_cb_est = ext_entry[0] if isinstance(ext_entry, tuple) else (ext_entry if ext_entry is not None else np.eye(3, dtype=np.float64))
        t_cb_est = np.zeros(3, dtype=np.float64)

        # Build skipped reasons dictionary
        def make_skipped_reasons(has_loop_events: bool, ref_res: Optional[Dict[str, Any]] = None) -> dict[str, str]:
            reasons = {}
            if not req.closed_loop:
                reasons["endpoint_drift_meters"] = "Skipped: trajectory evaluated as open-loop (closed_loop=False)."
                reasons["endpoint_drift_pct"] = "Skipped: trajectory evaluated as open-loop (closed_loop=False)."
                reasons["drift_per_meter"] = "Skipped: trajectory evaluated as open-loop (closed_loop=False)."
            if not parsed_gt or parsed_gt.gt_type != "trajectory":
                reasons["ate_rmse_se3_meters"] = "Skipped: continuous trajectory ground truth not provided."
                reasons["rpe_translation_rmse_meters"] = "Skipped: continuous trajectory ground truth not provided."
            if not parsed_gt or parsed_gt.gt_type != "landmarks":
                reasons["landmark_position_error_rmse_m"] = "Skipped: landmark ground truth CSV not provided."
            if not parsed_gt or parsed_gt.gt_type != "waypoints":
                reasons["waypoint_position_error_rmse_m"] = "Skipped: waypoint ground truth CSV not provided."
            if not has_loop_events:
                reasons["loop_closure_residual"] = "Skipped: no repeat marker observations with >= 2.0s separation detected."
            if ref_res is not None:
                if ref_res.get("skip_reason"):
                    reasons["marker_ref_rmse_meters"] = ref_res["skip_reason"]
                for h_key in ("5s", "10s", "20s"):
                    if ref_res.get(f"err_{h_key}") is None:
                        reasons[f"early_drift_{h_key}_meters"] = f"Skipped: no overlapping visible marker reference within {h_key} horizon."
            return reasons

        # 1. IMU Dead Reckoning Baseline
        if req.include_imu_dead_reckoning:
            if progress_callback:
                progress_callback(38, "IMU_DEAD_RECKONING", "Running pure IMU dead-reckoning baseline...")
            t0 = time.time()
            try:
                dr_res = imu_service.dead_reckon(
                    DeadReckoningRequest(
                        dataset_id=ds_id,
                        use_gravity_alignment=True,
                        use_measured_bias=True,
                        decimation_step=req.decimation_step,
                    )
                )
                runtime = time.time() - t0
                pts = np.array([pt.position for pt in dr_res.trajectory], dtype=np.float64)
                ts = np.array([pt.t_sec for pt in dr_res.trajectory], dtype=np.float64)
                quats = [pt.quaternion_wxyz for pt in dr_res.trajectory]
                duration = dr_res.duration_seconds
                pm = self.compute_path_metrics(pts, closed_loop=req.closed_loop)

                ref_res = self.compute_marker_reference_metrics(
                    mapping_res=mapping_res,
                    sim_t0_ns=sim_t0_ns,
                    ts=ts,
                    pts=pts,
                    quats_wxyz=quats,
                    R_cb=R_cb_est,
                    t_cb=t_cb_est,
                    align_mode="CAUSAL_INIT",
                )
                if ref_res["all_errors"] is not None:
                    step_ref = max(1, len(ref_res["ref_times"]) // 400)
                    if marker_ref_error_times_sec is None:
                        marker_ref_error_times_sec = ref_res["ref_times"][::step_ref]
                    marker_ref_error_vs_time["IMU_DEAD_RECKONING"] = ref_res["all_errors"][::step_ref]

                gt_res = self.evaluate_ground_truth_for_method("IMU_DEAD_RECKONING", pts, ts, parsed_gt, mapping_res)
                if gt_res["errors"]:
                    error_vs_time["IMU_DEAD_RECKONING"] = gt_res["errors"]

                metrics = TrajectoryEvaluationMetrics(
                    method_name="IMU_DEAD_RECKONING",
                    total_states=len(dr_res.trajectory),
                    duration_seconds=round(duration, 3),
                    path_length_meters=pm["path_length"],
                    smoothed_path_length_meters=pm["path_length"],
                    raw_path_length_meters=pm["raw_path_length"],
                    endpoint_drift_meters=pm["endpoint_drift"],
                    endpoint_drift_pct=pm["endpoint_drift_pct"],
                    drift_per_meter=pm["drift_per_meter"],
                    early_drift_5s_meters=ref_res["err_5s"],
                    early_drift_10s_meters=ref_res["err_10s"],
                    early_drift_20s_meters=ref_res["err_20s"],
                    mean_position_jump_per_update_m=None,
                    max_position_jump_per_update_m=None,
                    runtime_seconds=round(runtime, 3),
                    realtime_factor=round(duration / max(0.001, runtime), 2),
                    closed_loop_evaluated=req.closed_loop,
                    ground_truth_available=gt_available,
                    ground_truth_notes=gt_note,
                    marker_ref_samples_count=ref_res["samples_count"],
                    marker_ref_rmse_meters=ref_res["rmse"],
                    marker_ref_mean_meters=ref_res["mean"],
                    marker_ref_max_meters=ref_res["max"],
                    marker_ref_evaluation_mode=ref_res["mode"],
                    ate_rmse_se3_meters=gt_res["ate_rmse_se3"],
                    ate_mean_se3_meters=gt_res["ate_mean_se3"],
                    ate_median_se3_meters=gt_res["ate_median_se3"],
                    ate_rmse_sim3_scale_aligned_meters=gt_res["ate_rmse_sim3"],
                    rpe_translation_rmse_meters=gt_res["rpe_trans"],
                    loop_closure_events_count=0,
                    mean_loop_position_residual_meters=None,
                    mean_loop_orientation_residual_deg=None,
                    max_loop_position_residual_meters=None,
                    landmark_position_error_rmse_m=gt_res["landmark_rmse"],
                    waypoint_position_error_rmse_m=gt_res["waypoint_rmse"],
                    metrics_skipped_reasons=make_skipped_reasons(has_loop_events=False, ref_res=ref_res),
                )
                methods_metrics.append(metrics)
                trajectories_overlay["IMU_DEAD_RECKONING"] = [
                    [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)]
                    for p in pts[::max(1, len(pts) // 300)]
                ]
            except Exception as e:
                notes.append(f"IMU Dead Reckoning failed: {str(e)}")

        # 2. ES-EKF without ArUco Updates (VIO / Kinematic baseline)
        if req.include_es_ekf_no_markers:
            if progress_callback:
                progress_callback(50, "ES_EKF_NO_MARKERS", "Running ES-EKF without ArUco updates baseline...")
            t0 = time.time()
            try:
                def _ekf_no_prog(pct: int, stage: str, msg: str) -> None:
                    if progress_callback:
                        progress_callback(50 + int((pct / 100.0) * 18), f"NO_MARKERS_{stage}", msg)

                ekf_no_markers = es_ekf_service.run_filter(
                    EsEkfRequest(
                        dataset_id=ds_id,
                        use_aruco_updates=False,
                    ),
                    progress_callback=_ekf_no_prog if progress_callback else None,
                )
                runtime = time.time() - t0
                pts = np.array([pt.position for pt in ekf_no_markers.trajectory], dtype=np.float64)
                ts = np.array([pt.t_sec for pt in ekf_no_markers.trajectory], dtype=np.float64)
                quats = [pt.quaternion_wxyz for pt in ekf_no_markers.trajectory]
                duration = ekf_no_markers.trajectory[-1].t_sec - ekf_no_markers.trajectory[0].t_sec if len(pts) > 1 else 0.0
                pm = self.compute_path_metrics(pts, closed_loop=req.closed_loop)

                ref_res = self.compute_marker_reference_metrics(
                    mapping_res=mapping_res,
                    sim_t0_ns=sim_t0_ns,
                    ts=ts,
                    pts=pts,
                    quats_wxyz=quats,
                    R_cb=R_cb_est,
                    t_cb=np.array(ekf_no_markers.t_cb_used, dtype=np.float64),
                    align_mode="CAUSAL_INIT",
                )
                if ref_res["all_errors"] is not None:
                    step_ref = max(1, len(ref_res["ref_times"]) // 400)
                    if marker_ref_error_times_sec is None:
                        marker_ref_error_times_sec = ref_res["ref_times"][::step_ref]
                    marker_ref_error_vs_time["ES_EKF_NO_MARKERS"] = ref_res["all_errors"][::step_ref]

                gt_res = self.evaluate_ground_truth_for_method("ES_EKF_NO_MARKERS", pts, ts, parsed_gt, mapping_res)
                if gt_res["errors"]:
                    error_vs_time["ES_EKF_NO_MARKERS"] = gt_res["errors"]

                metrics = TrajectoryEvaluationMetrics(
                    method_name="ES_EKF_NO_MARKERS",
                    total_states=len(ekf_no_markers.trajectory),
                    duration_seconds=round(duration, 3),
                    path_length_meters=pm["path_length"],
                    smoothed_path_length_meters=pm["path_length"],
                    raw_path_length_meters=pm["raw_path_length"],
                    endpoint_drift_meters=pm["endpoint_drift"],
                    endpoint_drift_pct=pm["endpoint_drift_pct"],
                    drift_per_meter=pm["drift_per_meter"],
                    early_drift_5s_meters=ref_res["err_5s"],
                    early_drift_10s_meters=ref_res["err_10s"],
                    early_drift_20s_meters=ref_res["err_20s"],
                    mean_position_jump_per_update_m=None,
                    max_position_jump_per_update_m=None,
                    runtime_seconds=round(runtime, 3),
                    realtime_factor=round(duration / max(0.001, runtime), 2),
                    closed_loop_evaluated=req.closed_loop,
                    ground_truth_available=gt_available,
                    ground_truth_notes=gt_note,
                    marker_ref_samples_count=ref_res["samples_count"],
                    marker_ref_rmse_meters=ref_res["rmse"],
                    marker_ref_mean_meters=ref_res["mean"],
                    marker_ref_max_meters=ref_res["max"],
                    marker_ref_evaluation_mode=ref_res["mode"],
                    ate_rmse_se3_meters=gt_res["ate_rmse_se3"],
                    ate_mean_se3_meters=gt_res["ate_mean_se3"],
                    ate_median_se3_meters=gt_res["ate_median_se3"],
                    ate_rmse_sim3_scale_aligned_meters=gt_res["ate_rmse_sim3"],
                    rpe_translation_rmse_meters=gt_res["rpe_trans"],
                    loop_closure_events_count=0,
                    mean_loop_position_residual_meters=None,
                    mean_loop_orientation_residual_deg=None,
                    max_loop_position_residual_meters=None,
                    landmark_position_error_rmse_m=gt_res["landmark_rmse"],
                    waypoint_position_error_rmse_m=gt_res["waypoint_rmse"],
                    metrics_skipped_reasons=make_skipped_reasons(has_loop_events=False, ref_res=ref_res),
                )
                methods_metrics.append(metrics)
                trajectories_overlay["ES_EKF_NO_MARKERS"] = [
                    [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)]
                    for p in pts[::max(1, len(pts) // 300)]
                ]
            except Exception as e:
                notes.append(f"ES-EKF without markers failed: {str(e)}")

        # 3. ES-EKF with ArUco Updates (Full Visual-Inertial SLAM)
        if req.include_es_ekf_with_markers:
            if progress_callback:
                progress_callback(70, "ES_EKF_WITH_MARKERS", "Running full ES-EKF with ArUco updates...")
            t0 = time.time()
            try:
                def _ekf_with_prog(pct: int, stage: str, msg: str) -> None:
                    if progress_callback:
                        progress_callback(70 + int((pct / 100.0) * 25), f"WITH_MARKERS_{stage}", msg)

                ekf_with_markers = es_ekf_service.run_filter(
                    EsEkfRequest(
                        dataset_id=ds_id,
                        use_aruco_updates=True,
                        use_saved_map=(ds_dir / "room_map.json").is_file(),
                    ),
                    progress_callback=_ekf_with_prog if progress_callback else None,
                )
                runtime = time.time() - t0
                pts = np.array([pt.position for pt in ekf_with_markers.trajectory], dtype=np.float64)
                ts = np.array([pt.t_sec for pt in ekf_with_markers.trajectory], dtype=np.float64)
                quats = [pt.quaternion_wxyz for pt in ekf_with_markers.trajectory]
                duration = ekf_with_markers.trajectory[-1].t_sec - ekf_with_markers.trajectory[0].t_sec if len(pts) > 1 else 0.0
                pm = self.compute_path_metrics(pts, closed_loop=req.closed_loop)

                ext_entry_now = ekf_extrinsic_cache.get(ds_id)
                R_cb_now = ext_entry_now[0] if isinstance(ext_entry_now, tuple) else (ext_entry_now if ext_entry_now is not None else R_cb_est)
                t_cb_now = np.array(ekf_with_markers.t_cb_used, dtype=np.float64)

                ref_res = self.compute_marker_reference_metrics(
                    mapping_res=mapping_res,
                    sim_t0_ns=sim_t0_ns,
                    ts=ts,
                    pts=pts,
                    quats_wxyz=quats,
                    R_cb=R_cb_now,
                    t_cb=t_cb_now,
                    align_mode="DIRECT",
                    holdout_stride=None,
                )
                if ref_res["all_errors"] is not None:
                    step_ref = max(1, len(ref_res["ref_times"]) // 400)
                    if marker_ref_error_times_sec is None:
                        marker_ref_error_times_sec = ref_res["ref_times"][::step_ref]
                    marker_ref_error_vs_time["ES_EKF_WITH_MARKERS"] = ref_res["all_errors"][::step_ref]

                loop_res = self.compute_loop_closure_from_innovations(ekf_with_markers.marker_innovations)
                gt_res = self.evaluate_ground_truth_for_method("ES_EKF_WITH_MARKERS", pts, ts, parsed_gt, mapping_res)
                if gt_res["errors"]:
                    error_vs_time["ES_EKF_WITH_MARKERS"] = gt_res["errors"]
                if gt_res["landmark_errors"]:
                    landmark_summary = gt_res["landmark_errors"]
                if gt_res["waypoint_errors"]:
                    waypoint_summary = gt_res["waypoint_errors"]

                has_loops = loop_res["loop_closure_events_count"] > 0
                metrics = TrajectoryEvaluationMetrics(
                    method_name="ES_EKF_WITH_MARKERS",
                    total_states=len(ekf_with_markers.trajectory),
                    duration_seconds=round(duration, 3),
                    path_length_meters=pm["path_length"],
                    smoothed_path_length_meters=pm["path_length"],
                    raw_path_length_meters=pm["raw_path_length"],
                    endpoint_drift_meters=pm["endpoint_drift"],
                    endpoint_drift_pct=pm["endpoint_drift_pct"],
                    drift_per_meter=pm["drift_per_meter"],
                    early_drift_5s_meters=ref_res["err_5s"],
                    early_drift_10s_meters=ref_res["err_10s"],
                    early_drift_20s_meters=ref_res["err_20s"],
                    mean_position_jump_per_update_m=ekf_with_markers.mean_position_jump_per_update_m,
                    max_position_jump_per_update_m=ekf_with_markers.max_position_jump_per_update_m,
                    runtime_seconds=round(runtime, 3),
                    realtime_factor=round(duration / max(0.001, runtime), 2),
                    closed_loop_evaluated=req.closed_loop,
                    ground_truth_available=gt_available,
                    ground_truth_notes=gt_note,
                    marker_ref_samples_count=ref_res["samples_count"],
                    marker_ref_rmse_meters=ref_res["rmse"],
                    marker_ref_mean_meters=ref_res["mean"],
                    marker_ref_max_meters=ref_res["max"],
                    marker_ref_evaluation_mode=ref_res["mode"],
                    ate_rmse_se3_meters=gt_res["ate_rmse_se3"],
                    ate_mean_se3_meters=gt_res["ate_mean_se3"],
                    ate_median_se3_meters=gt_res["ate_median_se3"],
                    ate_rmse_sim3_scale_aligned_meters=gt_res["ate_rmse_sim3"],
                    rpe_translation_rmse_meters=gt_res["rpe_trans"],
                    loop_closure_events_count=loop_res["loop_closure_events_count"],
                    mean_loop_position_residual_meters=loop_res["mean_loop_position_residual_meters"],
                    mean_loop_orientation_residual_deg=loop_res["mean_loop_orientation_residual_deg"],
                    max_loop_position_residual_meters=loop_res["max_loop_position_residual_meters"],
                    landmark_position_error_rmse_m=gt_res["landmark_rmse"],
                    waypoint_position_error_rmse_m=gt_res["waypoint_rmse"],
                    metrics_skipped_reasons=make_skipped_reasons(has_loop_events=has_loops, ref_res=ref_res),
                )
                methods_metrics.append(metrics)
                trajectories_overlay["ES_EKF_WITH_MARKERS"] = [
                    [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)]
                    for p in pts[::max(1, len(pts) // 300)]
                ]
            except Exception as e:
                notes.append(f"ES-EKF with markers failed: {str(e)}")

        # 4. Hold-Out ES-EKF (fusing only every Nth marker observation; evaluated on held-out 3/4)
        if req.include_es_ekf_with_markers and req.include_es_ekf_holdout and mapping_res and mapping_res.trajectory and len(mapping_res.trajectory) >= 8:
            if progress_callback:
                progress_callback(88, "ES_EKF_HOLDOUT", f"Running hold-out ES-EKF (update_stride={req.holdout_update_stride})...")
            t0 = time.time()
            try:
                ekf_hold = es_ekf_service.run_filter(
                    EsEkfRequest(
                        dataset_id=ds_id,
                        use_aruco_updates=True,
                        use_saved_map=(ds_dir / "room_map.json").is_file(),
                        update_stride=req.holdout_update_stride,
                    )
                )
                runtime = time.time() - t0
                pts = np.array([pt.position for pt in ekf_hold.trajectory], dtype=np.float64)
                ts = np.array([pt.t_sec for pt in ekf_hold.trajectory], dtype=np.float64)
                quats = [pt.quaternion_wxyz for pt in ekf_hold.trajectory]
                duration = ekf_hold.trajectory[-1].t_sec - ekf_hold.trajectory[0].t_sec if len(pts) > 1 else 0.0
                pm = self.compute_path_metrics(pts, closed_loop=req.closed_loop)

                ext_entry_now = ekf_extrinsic_cache.get(ds_id)
                R_cb_now = ext_entry_now[0] if isinstance(ext_entry_now, tuple) else (ext_entry_now if ext_entry_now is not None else R_cb_est)
                t_cb_now = np.array(ekf_hold.t_cb_used, dtype=np.float64)

                ref_res = self.compute_marker_reference_metrics(
                    mapping_res=mapping_res,
                    sim_t0_ns=sim_t0_ns,
                    ts=ts,
                    pts=pts,
                    quats_wxyz=quats,
                    R_cb=R_cb_now,
                    t_cb=t_cb_now,
                    align_mode="DIRECT",
                    holdout_stride=req.holdout_update_stride,
                )
                if ref_res["all_errors"] is not None:
                    step_ref = max(1, len(ref_res["ref_times"]) // 400)
                    if marker_ref_error_times_sec is None:
                        marker_ref_error_times_sec = ref_res["ref_times"][::step_ref]
                    marker_ref_error_vs_time["ES_EKF_WITH_MARKERS_HOLDOUT"] = ref_res["all_errors"][::step_ref]

                loop_res = self.compute_loop_closure_from_innovations(ekf_hold.marker_innovations)
                gt_res = self.evaluate_ground_truth_for_method("ES_EKF_WITH_MARKERS_HOLDOUT", pts, ts, parsed_gt, mapping_res)
                has_loops = loop_res["loop_closure_events_count"] > 0

                metrics_hold = TrajectoryEvaluationMetrics(
                    method_name="ES_EKF_WITH_MARKERS_HOLDOUT",
                    total_states=len(ekf_hold.trajectory),
                    duration_seconds=round(duration, 3),
                    path_length_meters=pm["path_length"],
                    smoothed_path_length_meters=pm["path_length"],
                    raw_path_length_meters=pm["raw_path_length"],
                    endpoint_drift_meters=pm["endpoint_drift"],
                    endpoint_drift_pct=pm["endpoint_drift_pct"],
                    drift_per_meter=pm["drift_per_meter"],
                    early_drift_5s_meters=ref_res["err_5s"],
                    early_drift_10s_meters=ref_res["err_10s"],
                    early_drift_20s_meters=ref_res["err_20s"],
                    mean_position_jump_per_update_m=ekf_hold.mean_position_jump_per_update_m,
                    max_position_jump_per_update_m=ekf_hold.max_position_jump_per_update_m,
                    runtime_seconds=round(runtime, 3),
                    realtime_factor=round(duration / max(0.001, runtime), 2),
                    closed_loop_evaluated=req.closed_loop,
                    ground_truth_available=gt_available,
                    ground_truth_notes=f"Hold-out evaluation: fused 1/{req.holdout_update_stride} visual updates; evaluated on remaining {req.holdout_update_stride - 1}/{req.holdout_update_stride} unseen marker frames.",
                    marker_ref_samples_count=ref_res["samples_count"],
                    marker_ref_rmse_meters=ref_res["rmse"],
                    marker_ref_mean_meters=ref_res["mean"],
                    marker_ref_max_meters=ref_res["max"],
                    marker_ref_evaluation_mode=ref_res["mode"],
                    ate_rmse_se3_meters=gt_res["ate_rmse_se3"],
                    ate_mean_se3_meters=gt_res["ate_mean_se3"],
                    ate_median_se3_meters=gt_res["ate_median_se3"],
                    ate_rmse_sim3_scale_aligned_meters=gt_res["ate_rmse_sim3"],
                    rpe_translation_rmse_meters=gt_res["rpe_trans"],
                    loop_closure_events_count=loop_res["loop_closure_events_count"],
                    mean_loop_position_residual_meters=loop_res["mean_loop_position_residual_meters"],
                    mean_loop_orientation_residual_deg=loop_res["mean_loop_orientation_residual_deg"],
                    max_loop_position_residual_meters=loop_res["max_loop_position_residual_meters"],
                    landmark_position_error_rmse_m=gt_res["landmark_rmse"],
                    waypoint_position_error_rmse_m=gt_res["waypoint_rmse"],
                    metrics_skipped_reasons=make_skipped_reasons(has_loop_events=has_loops, ref_res=ref_res),
                )
                methods_metrics.append(metrics_hold)
                trajectories_overlay["ES_EKF_WITH_MARKERS_HOLDOUT"] = [
                    [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)]
                    for p in pts[::max(1, len(pts) // 300)]
                ]
            except Exception as e:
                notes.append(f"Hold-out ES-EKF evaluation failed: {str(e)}")

        ref_overlay = None
        if mapping_res and mapping_res.trajectory:
            p_ref = np.array([pt.position_world for pt in mapping_res.trajectory], dtype=np.float64)
            ref_overlay = [
                [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)]
                for p in p_ref[::max(1, len(p_ref) // 300)]
            ]

        dr_m = next((m for m in methods_metrics if m.method_name == "IMU_DEAD_RECKONING"), None)
        if dr_m and dr_m.path_length_meters > 100.0:
            notes.append(
                f"Inertial baseline divergence analysis: static gravity alignment cancels gravity at t<=2s "
                f"(5s drift={dr_m.early_drift_5s_meters}m, 10s={dr_m.early_drift_10s_meters}m, 20s={dr_m.early_drift_20s_meters}m), "
                f"after which uncompensated MEMS accel bias & unobservable tilt/gyro bias random walk cause O(t^2..t^3) cubic drift ({dr_m.path_length_meters:.1f}m over {dr_m.duration_seconds:.1f}s)."
            )

        gt_overlay = None
        if parsed_gt and parsed_gt.trajectory_points is not None:
            p_gt = parsed_gt.trajectory_points
            gt_overlay = [
                [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)]
                for p in p_gt[::max(1, len(p_gt) // 300)]
            ]

        skipped_summary = make_skipped_reasons(has_loop_events=False)
        result_obj = DatasetEvaluationResult(
            dataset_id=ds_id,
            status="SUCCESS" if methods_metrics else "FAILED",
            closed_loop_evaluated=req.closed_loop,
            camera_frames_total=total_frames,
            frames_with_markers=frames_with_markers,
            marker_detection_rate_pct=round(det_rate, 2),
            methods_evaluated=methods_metrics,
            trajectories_overlay=trajectories_overlay,
            reference_trajectory=ref_overlay,
            ground_truth_trajectory=gt_overlay,
            error_vs_time=error_vs_time if error_vs_time else None,
            marker_ref_error_times_sec=marker_ref_error_times_sec,
            marker_ref_error_vs_time=marker_ref_error_vs_time if marker_ref_error_vs_time else None,
            landmark_errors=landmark_summary,
            waypoint_errors=waypoint_summary,
            detected_stops=detected_stops,
            waypoint_matches=waypoint_matches,
            warnings=eval_warnings,
            metrics_skipped_summary=skipped_summary,
            notes=notes,
        )
        try:
            self.save_evaluation_result(ds_id, result_obj)
        except Exception:
            pass
        if progress_callback:
            progress_callback(100, "COMPLETED", f"Benchmark completed ({len(methods_metrics)} method(s)).")
        return result_obj


evaluation_service = EvaluationService()
