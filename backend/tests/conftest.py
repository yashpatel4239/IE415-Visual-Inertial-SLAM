import csv
import json
import zipfile
from pathlib import Path
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.core.config import settings


@pytest.fixture
def test_client():
    return TestClient(app)


@pytest.fixture
def valid_dataset_zip(tmp_path: Path) -> Path:
    """Generates a geometrically and temporally valid mock dataset ZIP for Phase 1 testing."""
    session_dir = tmp_path / "dataset_test_valid"
    session_dir.mkdir(parents=True)
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True)

    # 1. Manifest
    manifest = {
        "format_version": "1.0",
        "session_id": "test_session_001",
        "device": {
            "manufacturer": "OPPO",
            "model": "CPH2599",
            "market_name": "OPPO F25 Pro",
            "android_version": 14,
            "sdk_int": 34,
            "camera_hardware_level": "LEVEL_3",
            "camera_timestamp_source": "REALTIME",
            "accel_uncalibrated_supported": True,
            "gyro_uncalibrated_supported": True,
            "accel_min_delay_us": 5000,
            "gyro_min_delay_us": 5000,
        },
        "camera_settings": {
            "target_resolution": {"width": 1920, "height": 1080},
            "capture_fps": 30,
            "focus_mode": "FIXED_INFINITY",
            "exposure_mode": "LOCKED",
        },
        "sensor_settings": {
            "accel_sampling_rate_hz": 200,
            "gyro_sampling_rate_hz": 200,
            "clock_source": "CLOCK_BOOTTIME_NANOS",
        },
    }
    with open(session_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    # 2. Frames & images.csv (10 frames at 30 Hz = 33.33ms interval)
    base_time_ns = 2_800_000_000_000
    images_rows = []
    for i in range(10):
        t_ns = base_time_ns + int(i * (1_000_000_000 / 30.0))
        fname = f"frames/frame_{i:06d}.jpg"
        # Generate 1920x1080 synthetic image
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        cv2.putText(img, f"Frame {i}", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (255, 255, 255), 4)
        cv2.imwrite(str(session_dir / fname), img)
        images_rows.append({
            "frame_index": i,
            "timestamp_nanos": t_ns,
            "file_name": fname,
            "exposure_time_nanos": 8_333_333,
        })

    with open(session_dir / "images.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_index", "timestamp_nanos", "file_name", "exposure_time_nanos"])
        writer.writeheader()
        writer.writerows(images_rows)

    # 3. IMU Accel & Gyro CSVs (60 samples at 200 Hz = 5ms interval)
    accel_rows = []
    gyro_rows = []
    for j in range(60):
        t_imu_ns = base_time_ns + int(j * (1_000_000_000 / 200.0))
        accel_rows.append({
            "timestamp_nanos": t_imu_ns,
            "ax": 0.05 + 0.01 * np.sin(j),
            "ay": 9.81 + 0.01 * np.cos(j),
            "az": 0.12,
        })
        gyro_rows.append({
            "timestamp_nanos": t_imu_ns,
            "wx": 0.001 * np.sin(j),
            "wy": 0.001 * np.cos(j),
            "wz": -0.0005,
        })

    with open(session_dir / "imu_accel.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp_nanos", "ax", "ay", "az"])
        writer.writeheader()
        writer.writerows(accel_rows)

    with open(session_dir / "imu_gyro.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp_nanos", "wx", "wy", "wz"])
        writer.writeheader()
        writer.writerows(gyro_rows)

    # 4. Pack into ZIP archive
    zip_path = tmp_path / "valid_dataset.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in session_dir.rglob("*"):
            if file.is_file():
                zf.write(file, arcname=file.relative_to(session_dir))

    return zip_path


@pytest.fixture
def non_monotonic_dataset_zip(tmp_path: Path) -> Path:
    """Generates an invalid dataset with non-monotonic timestamps to test error rejection."""
    session_dir = tmp_path / "dataset_test_invalid"
    session_dir.mkdir(parents=True)
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True)

    with open(session_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"session_id": "invalid_session"}, f)

    # Images with negative jump
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.imwrite(str(session_dir / "frames" / "frame_000000.jpg"), img)
    cv2.imwrite(str(session_dir / "frames" / "frame_000001.jpg"), img)

    with open(session_dir / "images.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_index", "timestamp_nanos", "file_name", "exposure_time_nanos"])
        writer.writeheader()
        writer.writerow({"frame_index": 0, "timestamp_nanos": 1000, "file_name": "frames/frame_000000.jpg", "exposure_time_nanos": 0})
        writer.writerow({"frame_index": 1, "timestamp_nanos": 500, "file_name": "frames/frame_000001.jpg", "exposure_time_nanos": 0})  # JUMP BACKWARD

    with open(session_dir / "imu_accel.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp_nanos", "ax", "ay", "az"])
        writer.writeheader()
        writer.writerow({"timestamp_nanos": 1000, "ax": 0, "ay": 9.8, "az": 0})

    with open(session_dir / "imu_gyro.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp_nanos", "wx", "wy", "wz"])
        writer.writeheader()
        writer.writerow({"timestamp_nanos": 1000, "wx": 0, "wy": 0, "wz": 0})

    zip_path = tmp_path / "non_monotonic_dataset.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in session_dir.rglob("*"):
            if file.is_file():
                zf.write(file, arcname=file.relative_to(session_dir))

    return zip_path

