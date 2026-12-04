import csv
import json
import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.core.timebase import (
    compute_sampling_stats,
    analyze_clock_synchronization,
)
from backend.app.models.schemas import (
    DatasetValidationResult,
    DatasetSummary,
    DeviceProbeInfo,
    CameraSettings,
    SensorSettings,
    ExtrinsicStatus,
    StreamStatsSchema,
)


class DatasetService:
    def __init__(
        self,
        upload_dir: Optional[Path] = None,
        extracted_dir: Optional[Path] = None,
        temp_dir: Optional[Path] = None,
    ):
        self._custom_upload_dir = upload_dir
        self._custom_extracted_dir = extracted_dir
        self._custom_temp_dir = temp_dir
        self.ensure_dirs()

    @property
    def upload_dir(self) -> Path:
        return self._custom_upload_dir or settings.UPLOAD_DIR

    @property
    def extracted_dir(self) -> Path:
        return self._custom_extracted_dir or settings.EXTRACTED_DIR

    @property
    def temp_dir(self) -> Path:
        return self._custom_temp_dir or settings.TEMP_DIR

    def ensure_dirs(self) -> None:
        try:
            self.upload_dir.mkdir(parents=True, exist_ok=True)
            self.extracted_dir.mkdir(parents=True, exist_ok=True)
            self.temp_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    def extract_and_validate(self, zip_path: Path, dataset_id: Optional[str] = None) -> DatasetValidationResult:
        """Safely unpacks a dataset ZIP and runs rigorous validation checks."""
        if dataset_id is None:
            dataset_id = zip_path.stem

        warnings: list[str] = []
        errors: list[str] = []

        # Check storage accessibility on F: drive
        if not settings.storage_accessible:
            if not settings.ensure_directories():
                errors.append(
                    settings.storage_error_message
                    or "Primary dataset storage on F: drive is unavailable. Please ensure drive F: is connected."
                )
                return self._create_failure_result(dataset_id, errors, warnings)

        try:
            self.ensure_dirs()
        except Exception as e:
            errors.append(f"Failed to access dataset storage on F: drive: {str(e)}")
            return self._create_failure_result(dataset_id, errors, warnings)

        target_dir = self.extracted_dir / dataset_id
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        # 1. Safe extraction (mitigate zip slip vulnerability)
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.infolist():
                    extracted_path = (target_dir / member.filename).resolve()
                    if not str(extracted_path).startswith(str(target_dir.resolve())):
                        raise ValueError(f"Zip traversal attempt detected in: {member.filename}")
                zf.extractall(target_dir)
        except Exception as e:
            errors.append(f"Failed to extract ZIP archive: {str(e)}")
            return self._create_failure_result(dataset_id, errors, warnings)

        # Handle potential nested single root directory inside zip
        root_dir = target_dir
        subdirs = [p for p in target_dir.iterdir() if p.is_dir() and p.name != "frames"]
        manifest_candidate = root_dir / "manifest.json"
        if not manifest_candidate.exists() and len(subdirs) == 1:
            nested_manifest = subdirs[0] / "manifest.json"
            if nested_manifest.exists():
                root_dir = subdirs[0]

        # 2. Check required files
        manifest_path = root_dir / "manifest.json"
        images_csv_path = root_dir / "images.csv"
        accel_csv_path = root_dir / "imu_accel.csv"
        gyro_csv_path = root_dir / "imu_gyro.csv"
        frames_dir = root_dir / "frames"
        if not frames_dir.exists() and (root_dir / "images").exists():
            frames_dir = root_dir / "images"

        manifest_data = {}
        if manifest_path.exists():
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest_data = json.load(f)
            except Exception as e:
                warnings.append(f"Corrupt manifest.json: {str(e)}")
        else:
            warnings.append("Missing manifest.json; using default unverified device assumptions.")

        device_info = self._parse_device_info(manifest_data)
        camera_settings = self._parse_camera_settings(manifest_data)
        sensor_settings = self._parse_sensor_settings(manifest_data)
        extrinsics = ExtrinsicStatus(
            status="UNVERIFIED",
            calibration_method="NONE",
            R_c_b=None,
            t_c_b=None,
        )

        # 3. Parse images.csv and verify frame files
        cam_timestamps: list[int] = []
        frame_files: list[str] = []
        if not images_csv_path.exists():
            errors.append("Missing images.csv in dataset archive.")
        else:
            try:
                with open(images_csv_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        raw_t = row.get("timestamp_nanos") or row.get("timestamp_ns") or 0
                        t = int(raw_t)
                        fname = row.get("file_name") or row.get("filename") or ""
                        cam_timestamps.append(t)
                        frame_files.append(fname)
            except Exception as e:
                errors.append(f"Failed parsing images.csv: {str(e)}")

        # 4. Verify JPEG frame existence and integrity
        preview_count = 0
        first_frame_path: Optional[str] = None
        if frames_dir.exists() and len(frame_files) > 0:
            preview_count = len(frame_files)
            sample_file = root_dir / frame_files[0]
            if sample_file.exists():
                first_frame_path = str(sample_file.relative_to(self.extracted_dir))
                img = cv2.imread(str(sample_file))
                if img is not None:
                    h, w = img.shape[:2]
                    camera_settings.achieved_resolution = [w, h]
                    if (w, h) != tuple(camera_settings.target_resolution):
                        if (w, h) == (1920, 1440):
                            # Recognized native 4:3 high-res sensor mode of OPPO CPH2603
                            pass
                        elif (w, h) not in settings.SUPPORTED_RESOLUTIONS:
                            warnings.append(
                                f"Non-standard image resolution detected ({w}x{h})."
                            )
                else:
                    errors.append(f"First frame {frame_files[0]} is not a readable image.")
            else:
                errors.append(f"Referenced frame {frame_files[0]} not found on disk.")
        else:
            if not frames_dir.exists():
                errors.append("Missing frames/ directory in dataset archive.")

        # 5. Parse IMU Accel CSV
        accel_timestamps: list[int] = []
        if not accel_csv_path.exists():
            errors.append("Missing imu_accel.csv in dataset archive.")
        else:
            try:
                with open(accel_csv_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        raw_t = row.get("timestamp_nanos") or row.get("timestamp_ns") or 0
                        accel_timestamps.append(int(raw_t))
            except Exception as e:
                errors.append(f"Failed parsing imu_accel.csv: {str(e)}")

        # 6. Parse IMU Gyro CSV
        gyro_timestamps: list[int] = []
        if not gyro_csv_path.exists():
            errors.append("Missing imu_gyro.csv in dataset archive.")
        else:
            try:
                with open(gyro_csv_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        raw_t = row.get("timestamp_nanos") or row.get("timestamp_ns") or 0
                        gyro_timestamps.append(int(raw_t))
            except Exception as e:
                errors.append(f"Failed parsing imu_gyro.csv: {str(e)}")

        # 7. Convert to numpy arrays & compute statistics
        np_cam = np.array(cam_timestamps, dtype=np.int64)
        np_accel = np.array(accel_timestamps, dtype=np.int64)
        np_gyro = np.array(gyro_timestamps, dtype=np.int64)

        cam_stats = compute_sampling_stats(np_cam, expected_interval_ms=1000.0 / 30.0)
        accel_stats = compute_sampling_stats(np_accel, expected_interval_ms=1000.0 / 200.0)
        gyro_stats = compute_sampling_stats(np_gyro, expected_interval_ms=1000.0 / 200.0)

        # Check strict monotonicity
        if not cam_stats.is_strictly_monotonic:
            errors.append(f"Camera timestamps contain {cam_stats.negative_step_count} non-monotonic steps.")
        if not accel_stats.is_strictly_monotonic:
            errors.append(f"Accelerometer timestamps contain {accel_stats.negative_step_count} non-monotonic steps.")
        if not gyro_stats.is_strictly_monotonic:
            errors.append(f"Gyroscope timestamps contain {gyro_stats.negative_step_count} non-monotonic steps.")

        # Check jitter thresholds
        if cam_stats.jitter_std_ms > settings.MAX_ACCEPTABLE_JITTER_MS:
            warnings.append(f"High camera timestamp jitter detected: {cam_stats.jitter_std_ms} ms std dev.")
        if accel_stats.jitter_std_ms > 2.0:
            warnings.append(f"Accelerometer jitter exceeds nominal 2.0ms bound: {accel_stats.jitter_std_ms} ms.")

        # 8. Timebase synchronization analysis
        offset_ns, uncertainty_ns, drift_ppm, clock_status, sync_warnings = analyze_clock_synchronization(
            np_cam, np_accel
        )
        warnings.extend(sync_warnings)

        is_valid = len(errors) == 0

        # Save validation results locally inside extracted dir for rapid API retrieval
        result = DatasetValidationResult(
            dataset_id=dataset_id,
            is_valid=is_valid,
            device=device_info,
            camera_settings=camera_settings,
            sensor_settings=sensor_settings,
            extrinsics=extrinsics,
            camera_stats=self._to_schema(cam_stats),
            accel_stats=self._to_schema(accel_stats),
            gyro_stats=self._to_schema(gyro_stats),
            clock_domain_status=clock_status,
            estimated_clock_offset_ns=offset_ns,
            offset_uncertainty_ns=uncertainty_ns,
            drift_rate_ppm=drift_ppm,
            warnings=warnings,
            errors=errors,
            preview_frame_count=preview_count,
            first_frame_path=first_frame_path,
        )

        with open(target_dir / "validation_summary.json", "w", encoding="utf-8") as f:
            f.write(result.model_dump_json(indent=2))

        return result

    def list_datasets(self) -> list[DatasetSummary]:
        summaries: list[DatasetSummary] = []
        seen_ids: set[str] = set()

        # 1. Scan primary extracted directory (F:\IE415_DATA\extracted)
        if self.extracted_dir.exists():
            for entry in self.extracted_dir.iterdir():
                if entry.is_dir():
                    summary = self._read_summary(entry)
                    if summary:
                        summaries.append(summary)
                        seen_ids.add(summary.dataset_id)

        # 2. Also check C: fallback extracted directory for pre-existing datasets (non-destructive)
        fallback_dir = settings.FALLBACK_DATA_DIR / "extracted"
        if fallback_dir.exists() and fallback_dir.resolve() != self.extracted_dir.resolve():
            for entry in fallback_dir.iterdir():
                if entry.is_dir() and entry.name not in seen_ids:
                    summary = self._read_summary(entry)
                    if summary:
                        summaries.append(summary)
                        seen_ids.add(summary.dataset_id)

        return summaries

    def _read_summary(self, dataset_dir: Path) -> Optional[DatasetSummary]:
        summary_file = dataset_dir / "validation_summary.json"
        if not summary_file.exists():
            return None
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                res = DatasetValidationResult(**data)
                return DatasetSummary(
                    dataset_id=res.dataset_id,
                    filename=f"{res.dataset_id}.zip",
                    upload_timestamp=datetime.now(timezone.utc).isoformat(),
                    is_valid=res.is_valid,
                    total_frames=res.camera_stats.sample_count,
                    duration_seconds=res.camera_stats.duration_seconds,
                    camera_fps=res.camera_stats.mean_rate_hz,
                    accel_hz=res.accel_stats.mean_rate_hz,
                    gyro_hz=res.gyro_stats.mean_rate_hz,
                    warnings_count=len(res.warnings),
                    errors_count=len(res.errors),
                    status="READY_FOR_CALIBRATION" if res.is_valid else "HAS_ERRORS",
                )
        except Exception:
            return None

    def get_dataset(self, dataset_id: str) -> Optional[DatasetValidationResult]:
        # Check primary extracted directory on F:
        summary_file = self.extracted_dir / dataset_id / "validation_summary.json"
        if summary_file.exists():
            try:
                with open(summary_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return DatasetValidationResult(**data)
            except Exception:
                pass

        # Check pre-existing dataset on C: if not found on F:
        fallback_summary = settings.FALLBACK_DATA_DIR / "extracted" / dataset_id / "validation_summary.json"
        if fallback_summary.exists():
            try:
                with open(fallback_summary, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return DatasetValidationResult(**data)
            except Exception:
                pass

        return None

    def _parse_device_info(self, data: dict) -> DeviceProbeInfo:
        d = data.get("device", {})
        return DeviceProbeInfo(
            manufacturer=d.get("manufacturer", "Unknown"),
            model=d.get("model", "Unknown"),
            market_name=d.get("market_name", "Unknown"),
            android_version=d.get("android_version", 0),
            sdk_int=d.get("sdk_int", 0),
            camera_hardware_level=d.get("camera_hardware_level", "UNKNOWN"),
            camera_timestamp_source=d.get("camera_timestamp_source", "UNKNOWN"),
            accel_uncalibrated_supported=d.get("accel_uncalibrated_supported", False),
            gyro_uncalibrated_supported=d.get("gyro_uncalibrated_supported", False),
            accel_min_delay_us=d.get("accel_min_delay_us", 0),
            gyro_min_delay_us=d.get("gyro_min_delay_us", 0),
        )

    def _parse_camera_settings(self, data: dict) -> CameraSettings:
        c = data.get("camera_settings", {})
        res = c.get("target_resolution", {})
        if isinstance(res, dict):
            target_res = [res.get("width", 1920), res.get("height", 1080)]
        elif isinstance(res, list) and len(res) == 2:
            target_res = res
        else:
            target_res = [1920, 1080]

        return CameraSettings(
            target_resolution=target_res,
            target_fps=float(c.get("capture_fps", 30.0)),
            focus_mode=c.get("focus_mode", "UNKNOWN"),
            exposure_mode=c.get("exposure_mode", "UNKNOWN"),
            exposure_time_ns=c.get("exposure_time_ns"),
            iso=c.get("iso"),
        )

    def _parse_sensor_settings(self, data: dict) -> SensorSettings:
        s = data.get("sensor_settings", {})
        return SensorSettings(
            accel_requested_hz=float(s.get("accel_sampling_rate_hz", 200.0)),
            gyro_requested_hz=float(s.get("gyro_sampling_rate_hz", 200.0)),
            clock_source=s.get("clock_source", "CLOCK_BOOTTIME"),
        )

    def _to_schema(self, stats) -> StreamStatsSchema:
        return StreamStatsSchema(
            sample_count=stats.sample_count,
            duration_seconds=stats.duration_seconds,
            mean_rate_hz=stats.mean_rate_hz,
            median_interval_ms=stats.median_interval_ms,
            min_interval_ms=stats.min_interval_ms,
            max_interval_ms=stats.max_interval_ms,
            jitter_std_ms=stats.jitter_std_ms,
            dropped_or_delayed_count=stats.dropped_or_delayed_count,
            is_strictly_monotonic=stats.is_strictly_monotonic,
            negative_step_count=stats.negative_step_count,
        )

    def _create_failure_result(self, dataset_id: str, errors: list[str], warnings: list[str]) -> DatasetValidationResult:
        empty_stats = StreamStatsSchema(
            sample_count=0,
            duration_seconds=0.0,
            mean_rate_hz=0.0,
            median_interval_ms=0.0,
            min_interval_ms=0.0,
            max_interval_ms=0.0,
            jitter_std_ms=0.0,
            dropped_or_delayed_count=0,
            is_strictly_monotonic=False,
            negative_step_count=0,
        )
        return DatasetValidationResult(
            dataset_id=dataset_id,
            is_valid=False,
            device=DeviceProbeInfo(),
            camera_settings=CameraSettings(),
            sensor_settings=SensorSettings(),
            extrinsics=ExtrinsicStatus(status="UNVERIFIED"),
            camera_stats=empty_stats,
            accel_stats=empty_stats,
            gyro_stats=empty_stats,
            clock_domain_status="EXTRACTION_FAILED",
            estimated_clock_offset_ns=0,
            offset_uncertainty_ns=0.0,
            drift_rate_ppm=0.0,
            warnings=warnings,
            errors=errors,
            preview_frame_count=0,
            first_frame_path=None,
        )


dataset_service = DatasetService()

