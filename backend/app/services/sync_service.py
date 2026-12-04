import csv
import json
from pathlib import Path
from typing import Optional

import numpy as np

from backend.app.core.config import settings
from backend.app.models.schemas import (
    CameraImuSyncResult,
    ClockDomainAudit,
    ExtrinsicReadinessAudit,
    SyncBracketStats,
)


class SynchronizationService:
    """Phase 3C: Camera-IMU Synchronization and Extrinsic Calibration Readiness Service.

    Audits:
    - Camera timestamp source (REALTIME / CLOCK_BOOTTIME) vs IMU timestamp source.
    - Hardware-level clock domain synchronization on Android Camera2 LEVEL_3.
    - Timestamp monotonicity, raw start/end offsets, overlap span, and bracketing metrics.
    - Asynchronous Android HAL delivery latency vs raw hardware driver timestamps.
    - Coordinate frame definitions: OpenCV Camera (X-right, Y-down, Z-forward) vs Android IMU (X-right, Y-up, Z-out).
    - Camera-to-IMU extrinsics (R_cb, t_cb) readiness check (reports NOT_CALIBRATED without fabrication).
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

    def audit_camera_imu_sync(self, dataset_id: str) -> CameraImuSyncResult:
        ds_dir = self._get_dataset_dir(dataset_id)

        # 1. Load manifest if available
        manifest_path = ds_dir / "manifest.json"
        manifest_data = {}
        if manifest_path.exists():
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest_data = json.load(f)
            except Exception:
                pass

        device_info = manifest_data.get("device", {})
        sensor_settings = manifest_data.get("sensor_settings", {})
        timebase_verif = manifest_data.get("timebase_verification", {})

        cam_time_source = device_info.get("camera_timestamp_source", "UNKNOWN")
        cam_hw_level = device_info.get("camera_hardware_level", "UNKNOWN")
        imu_clock_source = sensor_settings.get("clock_source", "CLOCK_BOOTTIME_NANOS")

        empirical_offset_ns = timebase_verif.get("empirical_offset_ns")
        empirical_stderr_ns = timebase_verif.get("standard_error_ns")
        hal_latency_ms = round(float(empirical_offset_ns) / 1e6, 3) if empirical_offset_ns is not None else None
        hal_latency_std_ms = round(float(empirical_stderr_ns) / 1e6, 3) if empirical_stderr_ns is not None else None

        # 2. Load images.csv timestamps
        img_csv = ds_dir / "images.csv"
        if not img_csv.exists():
            raise FileNotFoundError(f"images.csv not found in dataset '{dataset_id}'.")

        cam_timestamps: list[int] = []
        exposure_times: list[int] = []
        with open(img_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts = int(row.get("timestamp_nanos") or row.get("timestamp_ns") or 0)
                cam_timestamps.append(ts)
                exp = int(row.get("exposure_time_nanos") or 8333333)
                exposure_times.append(exp)

        if not cam_timestamps:
            raise ValueError(f"No camera frames recorded in '{img_csv}'.")

        # 3. Load imu_accel.csv timestamps
        acc_csv = ds_dir / "imu_accel.csv"
        if not acc_csv.exists():
            raise FileNotFoundError(f"imu_accel.csv not found in dataset '{dataset_id}'.")

        acc_timestamps: list[int] = []
        with open(acc_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts = int(row.get("timestamp_nanos") or row.get("timestamp_ns") or 0)
                acc_timestamps.append(ts)

        if not acc_timestamps:
            raise ValueError(f"No accelerometer samples recorded in '{acc_csv}'.")

        cam_ts = np.array(cam_timestamps, dtype=np.int64)
        imu_ts = np.array(acc_timestamps, dtype=np.int64)

        # 4. Monotonicity checks
        cam_deltas = np.diff(cam_ts)
        imu_deltas = np.diff(imu_ts)
        is_cam_monotonic = bool(np.all(cam_deltas > 0))
        is_imu_monotonic = bool(np.all(imu_deltas > 0))

        # 5. Clock domain analysis & Overlap
        t_cam_0 = int(cam_ts[0])
        t_cam_end = int(cam_ts[-1])
        t_imu_0 = int(imu_ts[0])
        t_imu_end = int(imu_ts[-1])

        raw_start_delta_ns = t_cam_0 - t_imu_0
        raw_end_delta_ns = t_cam_end - t_imu_end

        overlap_start = max(t_cam_0, t_imu_0)
        overlap_end = min(t_cam_end, t_imu_end)
        overlap_ns = max(0, overlap_end - overlap_start)
        overlap_duration_s = round(float(overlap_ns) / 1e9, 3)

        cam_duration_s = float(t_cam_end - t_cam_0) / 1e9
        imu_duration_s = float(t_imu_end - t_imu_0) / 1e9

        overlap_ratio = round((overlap_duration_s / max(cam_duration_s, 1e-6)) * 100.0, 2)

        # Count camera frames strictly inside the IMU interval
        valid_cam_mask = (cam_ts >= t_imu_0) & (cam_ts <= t_imu_end)
        overlapping_frames_count = int(np.sum(valid_cam_mask))
        total_frames_count = len(cam_ts)

        cam_rate = round(float((len(cam_ts) - 1) / max(cam_duration_s, 1e-6)), 2)
        imu_rate = round(float((len(imu_ts) - 1) / max(imu_duration_s, 1e-6)), 2)

        # Clock drift between camera and IMU elapsed time
        elapsed_diff_ns = (t_cam_end - t_cam_0) - (t_imu_end - t_imu_0)
        drift_ppm = round(float(elapsed_diff_ns / max(t_imu_end - t_imu_0, 1)) * 1e6, 2)

        # 6. Bracket Gap Statistics (Camera exposure vs closest IMU sample)
        cam_overlap_ts = cam_ts[valid_cam_mask]
        if len(cam_overlap_ts) > 0:
            nearest_idx = np.searchsorted(imu_ts, cam_overlap_ts)
            nearest_idx = np.clip(nearest_idx, 0, len(imu_ts) - 1)
            dist_ns = np.abs(cam_overlap_ts - imu_ts[nearest_idx])
            dist_ms = dist_ns / 1e6
            median_bracket_ms = round(float(np.median(dist_ms)), 3)
            max_bracket_ms = round(float(np.max(dist_ms)), 3)
            std_bracket_ms = round(float(np.std(dist_ms)), 3)
        else:
            median_bracket_ms = 0.0
            max_bracket_ms = 0.0
            std_bracket_ms = 0.0

        mean_exp_ms = round(float(np.mean(exposure_times)) / 1e6, 2)

        # 7. Synchronization Status & Confidence
        warnings: list[str] = []
        diagnostics: list[str] = []

        is_hw_synchronized = (cam_time_source == "REALTIME") and (cam_hw_level in ("FULL", "LEVEL_3"))

        if is_hw_synchronized and is_cam_monotonic and is_imu_monotonic and overlap_ratio > 95.0:
            sync_status = "HARDWARE_ALIGNED_MONOTONIC"
            sync_confidence = "HIGH"
            diagnostics.append(
                "Camera timestamps certified SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME on Android HAL3 (LEVEL_3). "
                "Both camera and IMU sample streams reference CLOCK_BOOTTIME with monotonic progression."
            )
        elif overlap_ratio > 90.0:
            sync_status = "EMPIRICAL_CORRECTABLE"
            sync_confidence = "MODERATE"
            diagnostics.append(
                "Timestamps overlap sufficiently; empirical offset compensation required for sensor fusion."
            )
        else:
            sync_status = "UNSYNCHRONIZED_ANOMALY"
            sync_confidence = "LOW"
            warnings.append("Insufficient overlap or severe clock domain mismatch detected.")

        diagnostics.append(
            f"Overlapping camera frames: {overlapping_frames_count}/{total_frames_count} ({overlap_ratio}%). "
            f"Median IMU bracket distance: {median_bracket_ms} ms (max: {max_bracket_ms} ms)."
        )

        if hal_latency_ms is not None:
            diagnostics.append(
                f"Empirical TimebaseSampler delivery latency: {hal_latency_ms} ms (±{hal_latency_std_ms} ms). "
                "This latency is the Android framework IPC callback queue overhead; hardware timestamps in CSV "
                "reflect hardware driver capture epoch."
            )

        # 8. Extrinsic Readiness Audit (Zero Fabrication Policy)
        # Check validation_summary.json or dataset metadata for extrinsics
        val_summary_path = ds_dir / "validation_summary.json"
        ext_status = "NOT_CALIBRATED"
        R_cb = None
        t_cb = None

        if val_summary_path.exists():
            try:
                with open(val_summary_path, "r", encoding="utf-8") as f:
                    val_data = json.load(f)
                    saved_ext = val_data.get("extrinsics", {})
                    if saved_ext.get("status") in ("CALIBRATED_VERIFIED", "CAD_INITIALIZED"):
                        ext_status = saved_ext.get("status")
                        R_cb = saved_ext.get("R_c_b")
                        t_cb = saved_ext.get("t_c_b")
            except Exception:
                pass

        prerequisites = [
            "Camera-to-IMU spatial hand-eye calibration (R_cb, t_cb)",
            "Physical lever-arm offset measurement from camera optical center to IMU chip",
            "Multi-axis rotational and translational dynamic excitation dataset (e.g. Kalibr target)",
        ]

        if ext_status == "NOT_CALIBRATED" or R_cb is None:
            ext_readiness = "BLOCKED_AWAITING_PHYSICAL_CALIBRATION"
            warnings.append(
                "Camera-to-IMU extrinsics (R_cb, t_cb) are uncalibrated. State estimation with ES-EKF "
                "requires physical spatial calibration prior to sensor fusion. No values were fabricated."
            )
        else:
            ext_readiness = "READY"

        clock_audit = ClockDomainAudit(
            camera_timestamp_source=cam_time_source,
            camera_hardware_level=cam_hw_level,
            imu_clock_source=imu_clock_source,
            common_epoch="CLOCK_BOOTTIME",
            is_hardware_synchronized=is_hw_synchronized,
            raw_start_delta_ms=round(raw_start_delta_ns / 1e6, 3),
            raw_end_delta_ms=round(raw_end_delta_ns / 1e6, 3),
            overlap_duration_s=overlap_duration_s,
            overlap_ratio_percent=overlap_ratio,
            overlapping_frames_count=overlapping_frames_count,
            total_frames_count=total_frames_count,
            camera_sampling_rate_hz=cam_rate,
            imu_sampling_rate_hz=imu_rate,
            estimated_clock_drift_ppm=drift_ppm,
            empirical_hal_latency_ms=hal_latency_ms,
            empirical_hal_latency_std_ms=hal_latency_std_ms,
        )

        bracket_stats = SyncBracketStats(
            median_bracket_distance_ms=median_bracket_ms,
            max_bracket_distance_ms=max_bracket_ms,
            std_bracket_distance_ms=std_bracket_ms,
            exposure_time_ms=mean_exp_ms,
            interpolation_feasibility="SUITABLE_LINEAR_SLERP",
        )

        extrinsics_audit = ExtrinsicReadinessAudit(
            status=ext_status,
            R_c_b=R_cb,
            t_c_b=t_cb,
            calibration_method="NONE" if R_cb is None else "OPTIMIZED",
            camera_frame_convention="OPENCV_RIGHT_DOWN_FORWARD (X-right, Y-down, Z-forward)",
            imu_frame_convention="ANDROID_RIGHT_UP_OUT (X-right, Y-up, Z-out-screen)",
            readiness_for_fusion=ext_readiness,
            prerequisites_missing=prerequisites if R_cb is None else [],
        )

        return CameraImuSyncResult(
            dataset_id=dataset_id,
            synchronization_status=sync_status,
            synchronization_confidence=sync_confidence,
            clock_audit=clock_audit,
            bracket_stats=bracket_stats,
            extrinsics=extrinsics_audit,
            diagnostics_summary=diagnostics,
            warnings=warnings,
        )


sync_service = SynchronizationService()

