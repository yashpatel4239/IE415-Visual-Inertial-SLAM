from fastapi import APIRouter, HTTPException, Query
from backend.app.models.schemas import (
    DeadReckoningRequest,
    DeadReckoningResult,
    ImuAnalysisResponse,
    PreintegrationRequest,
    PreintegrationResult,
)
from backend.app.services.imu_service import imu_service

router = APIRouter()


@router.get("/analysis/{dataset_id}", response_model=ImuAnalysisResponse)
def analyze_imu(
    dataset_id: str,
    static_window_duration: float = Query(
        default=1.0, ge=0.2, le=5.0, description="Duration in seconds of initial static window for bias estimation"
    ),
):
    """Analyzes raw accelerometer and gyroscope data from the specified dataset.

    Calculates sampling diagnostics, jitter metrics, zero-motion gyroscope bias,
    and gravity-aligned initial attitude.
    """
    try:
        return imu_service.analyze_imu(dataset_id, static_window_duration=static_window_duration)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"IMU analysis failed: {str(e)}")


@router.post("/preintegrate", response_model=PreintegrationResult)
def preintegrate_keyframes(request: PreintegrationRequest):
    """Computes on-manifold IMU preintegration between two camera keyframe indices.

    Calculates delta rotation (Euler and quaternion), delta velocity, and delta position
    over the inter-frame integration window.
    """
    try:
        return imu_service.preintegrate(request)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"IMU preintegration failed: {str(e)}")


@router.post("/dead-reckon", response_model=DeadReckoningResult)
def execute_dead_reckoning(request: DeadReckoningRequest):
    """Executes full-sequence IMU dead reckoning with gravity compensation.

    Computes 6-DOF orientation and 3D position/velocity trajectory over time.
    Includes explicit scientific notice regarding unconstrained inertial drift.
    """
    try:
        return imu_service.dead_reckon(request)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"IMU dead reckoning failed: {str(e)}")

