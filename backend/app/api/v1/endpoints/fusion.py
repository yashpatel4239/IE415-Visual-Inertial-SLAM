from typing import Optional
from fastapi import APIRouter, HTTPException, status

from backend.app.models.schemas import (
    EsEkfRequest,
    EsEkfResult,
)
from backend.app.services.es_ekf_service import es_ekf_service
from backend.app.services.task_manager import DatasetBusyError, dataset_task_manager

router = APIRouter()

# In-memory session cache: dataset_id -> EsEkfResult
_fusion_cache: dict[str, EsEkfResult] = {}


def _cache_and_persist_fusion(dataset_id: str, result: EsEkfResult) -> None:
    if result.status == "SUCCESS":
        _fusion_cache[dataset_id] = result
        try:
            es_ekf_service.save_es_ekf_result(dataset_id, result)
        except Exception:
            pass


@router.post("/{dataset_id}/run-es-ekf", response_model=EsEkfResult)
def run_es_ekf(
    dataset_id: str,
    request: Optional[EsEkfRequest] = None,
) -> EsEkfResult:
    """Executes 15-state Error-State Extended Kalman Filter (ES-EKF) visual-inertial fusion."""
    acquired, busy_msg = dataset_task_manager.try_acquire_dataset(dataset_id, "FUSION")
    if not acquired:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=busy_msg)

    try:
        req = request if request is not None else EsEkfRequest(dataset_id=dataset_id)
        if req.dataset_id != dataset_id:
            req = req.model_copy(update={"dataset_id": dataset_id})

        result = es_ekf_service.run_filter(req)
        _cache_and_persist_fusion(dataset_id, result)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"ES-EKF fusion failed: {str(e)}")
    finally:
        dataset_task_manager.release_dataset(dataset_id)


@router.post("/{dataset_id}/run-es-ekf/start", response_model=dict)
def start_run_es_ekf(
    dataset_id: str,
    request: Optional[EsEkfRequest] = None,
) -> dict:
    """Starts ES-EKF fusion in a non-blocking background job with progress tracking."""
    req = request if request is not None else EsEkfRequest(dataset_id=dataset_id)
    if req.dataset_id != dataset_id:
        req = req.model_copy(update={"dataset_id": dataset_id})

    try:
        return dataset_task_manager.start_background_job(
            dataset_id=dataset_id,
            job_type="FUSION",
            fn=lambda cb: es_ekf_service.run_filter(req, progress_callback=cb),
            on_success=lambda res: _cache_and_persist_fusion(dataset_id, res),
        )
    except DatasetBusyError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))


@router.get("/{dataset_id}/run-es-ekf/status", response_model=dict)
def get_run_es_ekf_status(dataset_id: str) -> dict:
    """Returns progress and result for the ES-EKF background job."""
    return dataset_task_manager.get_job_status(dataset_id, "FUSION")


@router.get("/{dataset_id}/es-ekf-result", response_model=EsEkfResult)
def get_es_ekf_result(dataset_id: str) -> EsEkfResult:
    """Retrieves an already-computed ES-EKF result from memory or disk (never auto-computes)."""
    if dataset_id in _fusion_cache:
        return _fusion_cache[dataset_id]

    try:
        saved = es_ekf_service.load_es_ekf_result(dataset_id)
        _fusion_cache[dataset_id] = saved
        return saved
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No ES-EKF result yet. Click Run ES-EKF Fusion.",
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to retrieve ES-EKF result: {str(e)}")

