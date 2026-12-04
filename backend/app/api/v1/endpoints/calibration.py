from typing import Optional
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import JSONResponse, Response
import cv2

from backend.app.models.schemas import (
    CalibrationRequest,
    CalibrationResult,
    CameraImuSyncResult,
    ExtrinsicCalibrationRequest,
    ExtrinsicCalibrationResult,
)
from backend.app.services.extrinsic_calibration_service import extrinsic_calibration_service
from backend.app.services.sync_service import sync_service
from backend.app.services.calibration_service import calibration_service
from backend.app.core.config import settings

router = APIRouter()


@router.get("/target-spec")
def get_target_specification():
    """Returns printable checkerboard target specifications and printing rules."""
    return calibration_service.get_target_specification()


@router.post("/calibrate", response_model=CalibrationResult)
def run_calibration(request: CalibrationRequest) -> CalibrationResult:
    """Executes OpenCV camera calibration on the specified dataset.
    
    Reports actual computed reprojection error, per-view errors, and coverage without default matrices.
    """
    try:
        result = calibration_service.calibrate_dataset(request)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Calibration error: {str(e)}")


@router.get("/current", response_model=CalibrationResult)
def get_active_calibration():
    """Returns the currently active camera calibration profile.
    
    Returns 404 if no valid calibration has been performed.
    """
    calib = calibration_service.get_active_calibration()
    if calib is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No camera calibration profile found. Please run calibration on a checkerboard dataset.",
        )
    return calib


@router.get("/{dataset_id}/preview/{frame_index}")
def get_calibration_frame_preview(
    dataset_id: str,
    frame_index: int,
    pattern_cols: int = 6,
    pattern_rows: int = 9,
):
    """Draws detected checkerboard corners onto the requested frame for visual inspection."""
    dataset_dir = settings.EXTRACTED_DIR / dataset_id
    if not dataset_dir.exists():
        fallback = settings.FALLBACK_DATA_DIR / "extracted" / dataset_id
        if fallback.exists():
            dataset_dir = fallback
        else:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found")

    frames_dir = dataset_dir / "frames"
    if not frames_dir.exists() and (dataset_dir / "images").exists():
        frames_dir = dataset_dir / "images"

    frame_files = sorted([p for p in frames_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if frame_index < 0 or frame_index >= len(frame_files):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frame index out of range")

    img = cv2.imread(str(frame_files[frame_index]))
    if img is None:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Could not read frame")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    c, r = pattern_cols, pattern_rows

    # Primary detection
    found, corners = cv2.findChessboardCornersSB(gray, (c, r), cv2.CALIB_CB_EXHAUSTIVE)
    if not found or corners is None:
        found, corners = cv2.findChessboardCorners(gray, (c, r), cv2.CALIB_CB_ADAPTIVE_THRESH)

    # Check 90° rotation fallback (portrait/landscape)
    if (not found or corners is None) and c != r:
        found, corners = cv2.findChessboardCornersSB(gray, (r, c), cv2.CALIB_CB_EXHAUSTIVE)
        if not found or corners is None:
            found, corners = cv2.findChessboardCorners(gray, (r, c), cv2.CALIB_CB_ADAPTIVE_THRESH)
        if found and corners is not None:
            c, r = pattern_rows, pattern_cols

    annotated = img.copy()
    if found and corners is not None:
        cv2.drawChessboardCorners(annotated, (c, r), corners, found)
        cv2.putText(
            annotated, f"CORNERS DETECTED: {c}x{r} | {frame_files[frame_index].name}",
            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA
        )
    else:
        cv2.putText(
            annotated, f"NO CHECKERBOARD DETECTED ({pattern_cols}x{pattern_rows}) | {frame_files[frame_index].name}",
            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA
        )

    success, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to encode image")

    return Response(content=buffer.tobytes(), media_type="image/jpeg")



@router.get("/{dataset_id}/sync-readiness", response_model=CameraImuSyncResult)
@router.get("/{dataset_id}/camera-imu-sync", response_model=CameraImuSyncResult)
def audit_camera_imu_sync(dataset_id: str):
    """Phase 3C: Audits Camera-IMU synchronization, clock domains, and extrinsic calibration readiness.

    Verifies Android REALTIME camera vs CLOCK_BOOTTIME IMU timestamps, overlap coverage,
    interpolation bracketing distance, and extrinsic status (NOT_CALIBRATED).
    """
    try:
        return sync_service.audit_camera_imu_sync(dataset_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Sync audit failed: {str(e)}")


@router.post("/{dataset_id}/calibrate-extrinsics", response_model=ExtrinsicCalibrationResult)
def calibrate_camera_imu_extrinsics(
    dataset_id: str,
    request: Optional[ExtrinsicCalibrationRequest] = None,
):
    """Phase 4A: Estimates physical camera-to-body rotation R_cb via Hand-Eye calibration.

    Matches ArUco 6-DoF relative rotations A_k against high-rate gyro rotations B_k.
    Solves A_k * R_cb = R_cb * B_k using closed-form Quaternion SVD and validates on held-out motion pairs.
    """
    try:
        req = request if request is not None else ExtrinsicCalibrationRequest(dataset_id=dataset_id)
        if req.dataset_id != dataset_id:
            req = req.model_copy(update={"dataset_id": dataset_id})
        return extrinsic_calibration_service.calibrate_rotational_extrinsics(req)
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Extrinsic calibration failed: {str(e)}")
