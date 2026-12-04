import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.models.schemas import CalibrationRequest, CheckerboardSpec
from backend.app.services.calibration_service import calibration_service


def test_target_specification():
    """Verify primary checkerboard specifications match verified physical target: 6x9 inner, 20mm square."""
    spec = calibration_service.get_target_specification()
    assert spec["pattern_type"] == "CHECKERBOARD"
    assert spec["inner_corners"]["cols"] == 6
    assert spec["inner_corners"]["rows"] == 9
    assert spec["square_count"]["cols"] == 7
    assert spec["square_count"]["rows"] == 10
    assert spec["square_size_mm"] == 20.0
    assert spec["total_pattern_width_mm"] == 140.0
    assert spec["total_pattern_height_mm"] == 200.0
    assert "100%" in spec["print_scale_instruction"]
    assert spec["provisional_quality_target_rmse_pixels"] == 0.60


def test_uncalibrated_returns_404_or_none(test_client: TestClient, tmp_path: Path):
    """Verify that when no calibration has been performed, system does not return fake default matrices."""
    # Use empty calib dir
    service = calibration_service.__class__(calib_dir=tmp_path / "empty_calib")
    assert service.get_active_calibration() is None


@pytest.fixture
def synthetic_calibration_dataset(tmp_path: Path) -> str:
    """Generates a synthetic calibration dataset with known ground-truth K and D."""
    session_id = "test_synthetic_calib"
    session_dir = settings.EXTRACTED_DIR / session_id
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    w, h = 1920, 1440
    cols, rows = 6, 9
    sq = 70
    bw, bh = (cols + 1) * sq, (rows + 1) * sq
    board = np.ones((bh + 140, bw + 140, 3), dtype=np.uint8) * 255

    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 1:
                board[70 + r * sq : 70 + (r + 1) * sq, 70 + c * sq : 70 + (c + 1) * sq] = 0

    K_gt = np.array([[1500.0, 0, 960.0], [0, 1500.0, 720.0], [0, 0, 1.0]], dtype=np.float64)
    s = 0.020 / sq
    T_b = np.array([[s, 0, -(70 + sq) * s], [0, s, -(70 + sq) * s], [0, 0, 1]])

    poses = [
        (np.array([0.0, 0.0, 0.0]), np.array([[-0.08], [-0.08], [0.85]])),
        (np.array([0.15, 0.1, 0.05]), np.array([[-0.05], [-0.08], [0.9]])),
        (np.array([-0.15, -0.1, -0.05]), np.array([[-0.12], [-0.04], [0.95]])),
        (np.array([0.2, -0.15, 0.1]), np.array([[-0.06], [-0.02], [0.8]])),
        (np.array([-0.1, 0.2, -0.1]), np.array([[-0.10], [-0.06], [0.9]])),
        (np.array([0.05, -0.05, 0.15]), np.array([[-0.08], [-0.05], [0.82]])),
    ]

    for idx, (rvec, tvec) in enumerate(poses):
        R, _ = cv2.Rodrigues(rvec)
        H = K_gt @ np.hstack([R[:, :2], tvec]) @ T_b
        warped = cv2.warpPerspective(board, H, (w, h), borderValue=(240, 240, 240))
        frame_file = frames_dir / f"frame_{idx:06d}.jpg"
        cv2.imwrite(str(frame_file), warped)

    # Write manifest
    manifest = {
        "format_version": "1.0",
        "session_id": session_id,
        "device": {"manufacturer": "OPPO", "model": "CPH2603", "market_name": "OPPO CPH2603"},
        "camera_settings": {"target_resolution": {"width": 1920, "height": 1440}},
    }
    with open(session_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    return session_id


def test_synthetic_calibration_optimization(tmp_path: Path, synthetic_calibration_dataset: str):
    """Test that checkerboard calibration runs with 6x9 20mm spec and computes real reprojection errors in isolated calib dir."""
    isolated_service = calibration_service.__class__(calib_dir=tmp_path / "test_calib")
    request = CalibrationRequest(
        dataset_id=synthetic_calibration_dataset,
        board_type="CHECKERBOARD",
        checkerboard=CheckerboardSpec(pattern_cols=6, pattern_rows=9, square_size_mm=20.0)
    )

    result = isolated_service.calibrate_dataset(request)
    assert result.dataset_id == synthetic_calibration_dataset
    assert result.device_model == "CPH2603"
    assert result.image_resolution == [1920, 1440]
    assert result.camera_matrix.fx > 500.0
    assert result.camera_matrix.fy > 500.0
    assert 800.0 < result.camera_matrix.cx < 1100.0
    assert 600.0 < result.camera_matrix.cy < 850.0
    assert result.valid_views_count >= 3
    assert len(result.per_view_errors) == result.valid_views_count
    assert result.mean_reprojection_error_rmse >= 0.0
    assert result.grid_coverage_ratio > 0.0
    assert result.quality_assessment in ("ACCEPTABLE_PROVISIONAL", "SUB_OPTIMAL_HIGH_REPROJECTION", "POOR_HIGH_REPROJECTION_ERROR")

    # Verify synthetic profile is saved and retrievable in isolated test dir
    synthetic_file = tmp_path / "test_calib" / f"synthetic_{result.calibration_id}.json"
    assert synthetic_file.exists()

    # Verify diagnostics fields
    assert result.diagnostics is not None
    assert result.diagnostics.total_views_analyzed == 6
    assert result.diagnostics.detected_views_count == 6
    assert result.diagnostics.selected_views_count == 6
    assert result.diagnostics.rejected_views_count == 0
    assert result.diagnostics.sectors_covered_count >= 1
    assert "C" in result.diagnostics.sector_distribution or any(v > 0 for v in result.diagnostics.sector_distribution.values())


def test_constrained_distortion_models_and_heldout_split(tmp_path: Path, synthetic_calibration_dataset: str):
    """Verify FIX_K3 and FIX_K3_ZERO_TANGENT constrain coefficients to 0.0 and save_as_active=False does not write."""
    isolated_service = calibration_service.__class__(calib_dir=tmp_path / "constrained_calib")

    res_fix_k3 = isolated_service.calibrate_dataset(
        CalibrationRequest(
            dataset_id=synthetic_calibration_dataset,
            distortion_model="FIX_K3",
            save_as_active=False,
        )
    )
    assert res_fix_k3.distortion_model == "FIX_K3"
    assert res_fix_k3.distortion_coefficients.k3 == 0.0
    assert not (tmp_path / "constrained_calib" / "active_calibration.json").exists()

    res_radial2 = isolated_service.calibrate_dataset(
        CalibrationRequest(
            dataset_id=synthetic_calibration_dataset,
            distortion_model="FIX_K3_ZERO_TANGENT",
            save_as_active=False,
        )
    )
    assert res_radial2.distortion_model == "FIX_K3_ZERO_TANGENT"
    assert res_radial2.distortion_coefficients.k3 == 0.0
    assert res_radial2.distortion_coefficients.p1 == 0.0
    assert res_radial2.distortion_coefficients.p2 == 0.0

    det, size, _, _, _ = isolated_service._detect_checkerboards_in_dataset(synthetic_calibration_dataset, 6, 9, 0.020)
    ho = isolated_service.evaluate_heldout_split(det, size, distortion_model="FIX_K3_ZERO_TANGENT", train_fraction=0.70)
    assert ho["train_views"] >= 4
    assert ho["test_views"] >= 1
    assert ho["heldout_rmse"] >= 0.0
    assert ho["k3"] == 0.0 and ho["p1"] == 0.0 and ho["p2"] == 0.0


def test_intrinsics_crop_and_resize_adaptation():
    """Unit test for resolution adaptation: pure resize vs center-crop (1920x1440 -> 1920x1080)."""
    from backend.app.models.schemas import CalibrationResult, CameraMatrixSchema, DistortionCoefficientsSchema
    calib = CalibrationResult(
        calibration_id="calib_test_1920x1440",
        dataset_id="test_ds",
        device_model="TestPhone",
        created_at="2026-11-20T00:00:00",
        image_resolution=[1920, 1440],
        camera_matrix=CameraMatrixSchema(fx=1440.0, fy=1440.0, cx=960.0, cy=720.0),
        distortion_coefficients=DistortionCoefficientsSchema(k1=0.01, k2=-0.02, p1=0.001, p2=-0.001, k3=0.0),
        mean_reprojection_error_rmse=0.45,
        valid_views_count=20,
        total_views_analyzed=20,
        grid_coverage_ratio=0.85,
        per_view_errors=[],
        quality_assessment="OPTIMAL",
    )

    # 1. Exact match
    K_exact, D_exact = calibration_service.adapt_camera_matrix(calib, 1920, 1440)
    assert K_exact[0, 0] == 1440.0
    assert K_exact[0, 2] == 960.0
    assert K_exact[1, 2] == 720.0

    # 2. Centre-crop: 1920x1440 -> 1920x1080 (16:9 crop from 4:3 sensor)
    # y_offset = (1440 - 1080) / 2 = 180.0
    # cy' = 720.0 - 180.0 = 540.0
    # fx, fy unchanged
    K_crop, D_crop = calibration_service.adapt_camera_matrix(calib, 1920, 1080)
    assert K_crop[0, 0] == 1440.0
    assert K_crop[1, 1] == 1440.0
    assert K_crop[0, 2] == 960.0
    assert K_crop[1, 2] == 540.0
    np.testing.assert_allclose(D_crop, [0.01, -0.02, 0.001, -0.001, 0.0])

    # 3. Pure resize: 1920x1440 -> 960x720 (scale = 0.5)
    K_resize, _ = calibration_service.adapt_camera_matrix(calib, 960, 720)
    assert K_resize[0, 0] == 720.0
    assert K_resize[1, 1] == 720.0
    assert K_resize[0, 2] == 480.0
    assert K_resize[1, 2] == 360.0

    # 4. Unknown/ambiguous mode: refuse with clear ValueError
    with pytest.raises(ValueError, match="does not match calibration profile"):
        calibration_service.adapt_camera_matrix(calib, 1000, 500)


def test_diversity_frame_selection_filters_duplicates():
    """Verify that diversity selection filters out duplicate poses and preserves distinct ones."""
    w, h = 1920, 1440
    # Create mock detected frames with duplicated positions vs diverse positions
    mock_frames = []
    
    # 10 frames at center (identical pose and blur)
    for i in range(10):
        mock_frames.append({
            "frame_index": i,
            "frame_name": f"frame_{i:04d}.jpg",
            "corners": np.zeros((54, 1, 2), dtype=np.float32),
            "objp": np.zeros((54, 3), dtype=np.float32),
            "metrics": {
                "center": (960.0 + i * 2.0, 720.0 + i * 1.5),
                "norm_center": (0.5, 0.5),
                "area": 100000.0,
                "norm_area": 0.036,
                "sector": "C",
                "angle_deg": 45.0,
                "blur_score": 150.0 + i,
            }
        })
        
    # 4 distinct frames in corners
    corners_coords = [("TL", (200.0, 200.0)), ("TR", (1700.0, 200.0)), ("BL", (200.0, 1200.0)), ("BR", (1700.0, 1200.0))]
    for idx, (sec, (cx, cy)) in enumerate(corners_coords, start=10):
        mock_frames.append({
            "frame_index": idx,
            "frame_name": f"frame_{idx:04d}.jpg",
            "corners": np.zeros((54, 1, 2), dtype=np.float32),
            "objp": np.zeros((54, 3), dtype=np.float32),
            "metrics": {
                "center": (cx, cy),
                "norm_center": (cx / w, cy / h),
                "area": 90000.0,
                "norm_area": 0.032,
                "sector": sec,
                "angle_deg": 20.0 * idx,
                "blur_score": 200.0,
            }
        })

    # Add 1 blurry frame
    mock_frames.append({
        "frame_index": 14,
        "frame_name": "frame_0014.jpg",
        "corners": np.zeros((54, 1, 2), dtype=np.float32),
        "objp": np.zeros((54, 3), dtype=np.float32),
        "metrics": {
            "center": (500.0, 500.0),
            "norm_center": (500.0 / w, 500.0 / h),
            "area": 90000.0,
            "norm_area": 0.032,
            "sector": "ML",
            "angle_deg": 10.0,
            "blur_score": 5.0,  # very low sharpness
        }
    })

    selected, rejections = calibration_service._select_diverse_views(mock_frames, w, h, min_target_views=5, max_target_views=15)
    
    # Should select all 4 corners + 1 or 2 center views, rejecting near duplicates
    assert len(selected) < len(mock_frames)
    assert rejections["NEAR_DUPLICATE"] >= 5
    # Sectors in selected should include TL, TR, BL, BR, C
    selected_sectors = {s["metrics"]["sector"] for s in selected}
    assert "TL" in selected_sectors
    assert "TR" in selected_sectors
    assert "BL" in selected_sectors
    assert "BR" in selected_sectors
    assert "C" in selected_sectors
