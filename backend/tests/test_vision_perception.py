import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.services.vision_service import vision_service
from backend.app.services.calibration_service import calibration_service


def test_aruco_detection_and_scale_ambiguity():
    """Verify ArUco detection recognizes DICT_4X4_50 and tags pose as UNSCALED_NO_CALIBRATION if marker size is missing."""
    img = np.ones((1440, 1920, 3), dtype=np.uint8) * 255

    # Generate marker ID 5 from DICT_4X4_50
    dict_4x4 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_img = cv2.aruco.generateImageMarker(dict_4x4, 5, 300)

    # Place marker in center of image
    y_off, x_off = 570, 810
    img[y_off:y_off + 300, x_off:x_off + 300] = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)

    # Case 1: No marker size and no calibration -> Scale must be UNSCALED_NO_CALIBRATION
    detections = vision_service.detect_aruco_markers(img, marker_size_m=None)
    assert len(detections) == 1
    assert detections[0].marker_id == 5
    assert len(detections[0].corners_2d) == 4
    assert detections[0].rvec is None
    assert detections[0].tvec is None
    assert detections[0].scale_status == "UNSCALED_NO_CALIBRATION"

    # Case 2: Calibrated K, D and explicit measured marker size -> METRIC_ANCHORED
    K = np.array([
        [1500.0, 0.0, 960.0],
        [0.0, 1500.0, 720.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    measured_size_m = 0.10  # 10 cm physically measured

    metric_detections = vision_service.detect_aruco_markers(
        img,
        marker_size_m=measured_size_m,
        camera_matrix=K,
        dist_coeffs=D,
    )
    assert len(metric_detections) == 1
    assert metric_detections[0].scale_status == "METRIC_ANCHORED"
    assert metric_detections[0].rvec is not None
    assert metric_detections[0].tvec is not None
    assert metric_detections[0].distance_meters is not None
    assert metric_detections[0].distance_meters > 0.0


def test_klt_feature_tracking_and_scale_ambiguity():
    """Verify KLT optical flow tracks features and tags motion as UNSCALED_RELATIVE."""
    w, h = 1920, 1440
    img1 = np.zeros((h, w, 3), dtype=np.uint8)

    # Draw sharp corner features
    np.random.seed(42)
    for _ in range(30):
        cx = np.random.randint(200, w - 200)
        cy = np.random.randint(200, h - 200)
        cv2.rectangle(img1, (cx, cy), (cx + 20, cy + 20), (255, 255, 255), -1)

    # Image 2 is translated by 6 pixels to the right, 3 pixels down
    M = np.float32([[1, 0, 6], [0, 1, 3]])
    img2 = cv2.warpAffine(img1, M, (w, h))

    tracks = vision_service.track_klt_features(img1, img2, max_features=50)
    assert len(tracks) > 5

    # Check detected motion matches synthetic displacement
    dxs = [t.motion_vector[0] for t in tracks]
    dys = [t.motion_vector[1] for t in tracks]
    assert abs(np.median(dxs) - 6.0) < 0.5
    assert abs(np.median(dys) - 3.0) < 0.5


def test_real_dataset_1920x1440_perception():
    """Verify perception pipeline on the real OPPO CPH2603 dataset (1920x1440)."""
    dataset_id = "dataset_20261102_102541"
    dataset_dir = settings.EXTRACTED_DIR / dataset_id
    if not dataset_dir.exists():
        pytest.skip(f"Real dataset '{dataset_id}' not in F: storage.")

    # Process frame 1 (tracks features from frame 0)
    result = vision_service.process_frame(dataset_id=dataset_id, frame_index=1, marker_size_m=None)
    assert result.dataset_id == dataset_id
    assert result.frame_index == 1
    assert result.resolution == [1920, 1440]
    assert result.visual_odometry_scale_status == "UNSCALED_RELATIVE"
    assert result.processing_time_ms > 0.0

    # Generate annotated frame
    annotated = vision_service.generate_annotated_frame(dataset_id=dataset_id, frame_index=1)
    assert annotated.shape == (1440, 1920, 3)

