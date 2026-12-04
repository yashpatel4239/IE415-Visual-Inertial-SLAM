from typing import Optional
from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import Response
import cv2

from backend.app.models.schemas import (
    FramePerceptionResult,
    RelativePoseEstimate,
    VisualOdometryRequest,
    VisualOdometryTrajectoryResult,
)
from backend.app.services.vision_service import vision_service
from backend.app.services.visual_odometry_service import visual_odometry_service

router = APIRouter()


@router.post("/{dataset_id}/process-frame/{frame_index}", response_model=FramePerceptionResult)
def process_frame_perception(
    dataset_id: str,
    frame_index: int,
    marker_size_m: Optional[float] = Query(
        default=None,
        description="Measured physical ArUco marker side length in meters (required for metric pose estimation).",
    ),
) -> FramePerceptionResult:
    """Detects ArUco markers and tracks visual features between consecutive frames.
    
    If marker_size_m is omitted or calibration is unconfigured, marker scale status
    is marked UNSCALED_NO_CALIBRATION. Visual odometry flow is tagged UNSCALED_RELATIVE.
    """
    try:
        result = vision_service.process_frame(
            dataset_id=dataset_id,
            frame_index=frame_index,
            marker_size_m=marker_size_m,
        )
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except (IndexError, ValueError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Perception error: {str(e)}")


@router.get("/{dataset_id}/annotated-frame/{frame_index}")
def get_annotated_frame(
    dataset_id: str,
    frame_index: int,
    marker_size_m: Optional[float] = Query(default=None),
    draw_features: bool = Query(default=True),
    draw_markers: bool = Query(default=True),
):
    """Returns rendered frame with ArUco bounding boxes, coordinate axes, and KLT optical flow motion vectors."""
    try:
        annotated_img = vision_service.generate_annotated_frame(
            dataset_id=dataset_id,
            frame_index=frame_index,
            marker_size_m=marker_size_m,
            draw_features=draw_features,
            draw_markers=draw_markers,
        )
        success, buffer = cv2.imencode(".jpg", annotated_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not success:
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to encode annotated image")

        return Response(content=buffer.tobytes(), media_type="image/jpeg")
    except (IndexError, ValueError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.get("/{dataset_id}/relative-pose", response_model=RelativePoseEstimate)
def estimate_relative_pose(
    dataset_id: str,
    frame_0: int = Query(default=0, ge=0),
    frame_1: int = Query(default=1, ge=0),
    max_features: int = Query(default=300, ge=20, le=1000),
):
    """Computes relative 6-DoF pose (R, t) between two frames via 5-point Essential Matrix estimation.

    Performs forward-backward KLT tracking, RANSAC inlier estimation, cheirality depth verification,
    and 3D point triangulation. Translation vector is normalized and explicitly tagged UNSCALED_RELATIVE.
    """
    try:
        return visual_odometry_service.estimate_relative_pose(
            dataset_id=dataset_id,
            frame_idx_0=frame_0,
            frame_idx_1=frame_1,
            max_features=max_features,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except (IndexError, ValueError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"VO relative pose failed: {str(e)}")


@router.post("/{dataset_id}/visual-odometry", response_model=VisualOdometryTrajectoryResult)
def track_visual_odometry(
    dataset_id: str,
    request: VisualOdometryRequest,
):
    """Tracks monocular visual odometry baseline across consecutive keyframes.

    Accumulates camera-relative trajectory poses and triangulates sparse 3D landmark points.
    Scale status is explicitly marked UNSCALED_RELATIVE with monocular scale notice.
    """
    try:
        # Override dataset_id from path if needed
        req = request.model_copy(update={"dataset_id": dataset_id})
        return visual_odometry_service.track_sequence(req)
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except (IndexError, ValueError) as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Visual Odometry tracking failed: {str(e)}")
