from typing import Optional
from fastapi import APIRouter, HTTPException, status

from backend.app.models.schemas import (
    EvaluationRequest,
    DatasetEvaluationResult,
)
from backend.app.services.evaluation_service import evaluation_service
from backend.app.services.task_manager import DatasetBusyError, dataset_task_manager

router = APIRouter()

# In-memory session cache: dataset_id -> DatasetEvaluationResult
_eval_cache: dict[str, DatasetEvaluationResult] = {}


def _cache_and_persist_eval(dataset_id: str, result: DatasetEvaluationResult) -> None:
    if result.status == "SUCCESS":
        _eval_cache[dataset_id] = result
        try:
            evaluation_service.save_evaluation_result(dataset_id, result)
        except Exception:
            pass


@router.post("/{dataset_id}/benchmark", response_model=DatasetEvaluationResult)
def run_benchmark(
    dataset_id: str,
    request: Optional[EvaluationRequest] = None,
) -> DatasetEvaluationResult:
    """Executes multi-method trajectory benchmark comparison on the dataset."""
    acquired, busy_msg = dataset_task_manager.try_acquire_dataset(dataset_id, "EVALUATION")
    if not acquired:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=busy_msg)

    try:
        req = request if request is not None else EvaluationRequest(dataset_id=dataset_id)
        if req.dataset_id != dataset_id:
            req = req.model_copy(update={"dataset_id": dataset_id})

        result = evaluation_service.evaluate_dataset(req)
        _cache_and_persist_eval(dataset_id, result)
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Benchmark evaluation failed: {str(e)}",
        )
    finally:
        dataset_task_manager.release_dataset(dataset_id)


@router.post("/{dataset_id}/benchmark/start", response_model=dict)
def start_benchmark(
    dataset_id: str,
    request: Optional[EvaluationRequest] = None,
) -> dict:
    """Starts the multi-method trajectory benchmark in a background job with progress tracking."""
    req = request if request is not None else EvaluationRequest(dataset_id=dataset_id)
    if req.dataset_id != dataset_id:
        req = req.model_copy(update={"dataset_id": dataset_id})

    try:
        return dataset_task_manager.start_background_job(
            dataset_id=dataset_id,
            job_type="EVALUATION",
            fn=lambda cb: evaluation_service.evaluate_dataset(req, progress_callback=cb),
            on_success=lambda res: _cache_and_persist_eval(dataset_id, res),
        )
    except DatasetBusyError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))


@router.get("/{dataset_id}/benchmark/status", response_model=dict)
def get_benchmark_status(dataset_id: str) -> dict:
    """Returns progress and result for the benchmark background job."""
    return dataset_task_manager.get_job_status(dataset_id, "EVALUATION")


@router.get("/{dataset_id}/benchmark", response_model=DatasetEvaluationResult)
def get_benchmark(dataset_id: str) -> DatasetEvaluationResult:
    """Retrieves an already-computed benchmark result from memory or disk (never auto-runs)."""
    if dataset_id in _eval_cache:
        return _eval_cache[dataset_id]

    try:
        saved = evaluation_service.load_evaluation_result(dataset_id)
        _eval_cache[dataset_id] = saved
        return saved
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No result yet, click Run Benchmark",
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve benchmark result: {str(e)}",
        )

