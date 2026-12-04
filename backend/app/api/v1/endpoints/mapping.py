from typing import Optional
from fastapi import APIRouter, HTTPException, status

from backend.app.models.schemas import (
    MappingRequest,
    RoomMapResult,
)
from backend.app.services.mapping_service import room_mapping_service
from backend.app.services.task_manager import DatasetBusyError, dataset_task_manager

router = APIRouter()

# In-memory session cache for room maps: dataset_id -> RoomMapResult
_map_cache: dict[str, RoomMapResult] = {}


@router.post("/{dataset_id}/build-room-map", response_model=RoomMapResult)
def build_room_map(
    dataset_id: str,
    request: Optional[MappingRequest] = None,
) -> RoomMapResult:
    """Builds a metric room coordinate frame {W} anchored to the primary fiducial (Marker 0)."""
    acquired, busy_msg = dataset_task_manager.try_acquire_dataset(dataset_id, "MAPPING")
    if not acquired:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=busy_msg)

    try:
        req = request if request is not None else MappingRequest(dataset_id=dataset_id)
        if req.dataset_id != dataset_id:
            req = req.model_copy(update={"dataset_id": dataset_id})

        result = room_mapping_service.build_room_map(req)
        if result.status == "SUCCESS":
            _map_cache[dataset_id] = result
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Room mapping failed: {str(e)}")
    finally:
        dataset_task_manager.release_dataset(dataset_id)


@router.post("/{dataset_id}/build-room-map/start", response_model=dict)
def start_build_room_map(
    dataset_id: str,
    request: Optional[MappingRequest] = None,
) -> dict:
    """Starts room map construction in a non-blocking background job with progress tracking."""
    req = request if request is not None else MappingRequest(dataset_id=dataset_id)
    if req.dataset_id != dataset_id:
        req = req.model_copy(update={"dataset_id": dataset_id})

    def _on_success(res: RoomMapResult) -> None:
        if res.status == "SUCCESS":
            _map_cache[dataset_id] = res

    try:
        return dataset_task_manager.start_background_job(
            dataset_id=dataset_id,
            job_type="MAPPING",
            fn=lambda cb: room_mapping_service.build_room_map(req, progress_callback=cb),
            on_success=_on_success,
        )
    except DatasetBusyError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))


@router.get("/{dataset_id}/build-room-map/status", response_model=dict)
def get_build_room_map_status(dataset_id: str) -> dict:
    """Returns progress and result for the room mapping background job."""
    return dataset_task_manager.get_job_status(dataset_id, "MAPPING")


@router.get("/{dataset_id}/room-map", response_model=RoomMapResult)
def get_room_map(dataset_id: str) -> RoomMapResult:
    """Retrieves an already-built room map from memory or room_map.json (never auto-computes)."""
    if dataset_id in _map_cache:
        return _map_cache[dataset_id]

    try:
        saved = room_mapping_service.load_room_map(dataset_id)
        _map_cache[dataset_id] = saved
        return saved
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No room map yet. Click Build / Refresh Room Map.",
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to retrieve room map: {str(e)}")


@router.post("/{dataset_id}/save-room-map", response_model=dict)
def save_room_map(dataset_id: str) -> dict:
    """Explicitly persists room map to room_map.json in the dataset folder."""
    try:
        path = room_mapping_service.save_room_map(dataset_id)
        return {
            "status": "SUCCESS",
            "dataset_id": dataset_id,
            "saved_path": str(path),
            "message": "Room map saved successfully to disk."
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed saving room map: {str(e)}")


@router.post("/{dataset_id}/load-room-map", response_model=RoomMapResult)
def load_room_map(dataset_id: str) -> RoomMapResult:
    """Loads saved room_map.json from the dataset folder into memory."""
    try:
        result = room_mapping_service.load_room_map(dataset_id)
        _map_cache[dataset_id] = result
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed loading room map: {str(e)}")

