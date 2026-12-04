import shutil
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, Query, status
from fastapi.responses import FileResponse

from backend.app.core.config import settings
from backend.app.services.dataset_service import dataset_service
from backend.app.models.schemas import DatasetValidationResult, DatasetSummary

router = APIRouter()


@router.post("/upload", response_model=DatasetValidationResult, status_code=status.HTTP_201_CREATED)
async def upload_dataset(file: UploadFile = File(...)) -> DatasetValidationResult:
    """Receives an Android dataset ZIP archive, saves to F:\\IE415_DATA\\uploads, and extracts to F:\\IE415_DATA\\extracted.
    
    Uses streaming I/O via F:\\IE415_DATA\\temp to avoid allocating large chunks in RAM or spilling to C: drive.
    """
    # 1. Check storage health
    if not settings.storage_accessible:
        # Re-probe in case drive was just mounted
        if not settings.ensure_directories():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=settings.storage_error_message or "Storage volume on F: drive is unavailable. Please ensure F: is connected.",
            )

    if not file.filename or not file.filename.endswith(".zip"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must be a ZIP archive (.zip)",
        )

    clean_filename = Path(file.filename).name
    save_path = settings.UPLOAD_DIR / clean_filename
    temp_upload_path = settings.TEMP_DIR / f"upload_{clean_filename}.tmp"

    try:
        settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        settings.TEMP_DIR.mkdir(parents=True, exist_ok=True)

        # Stream file in chunks directly into F:\IE415_DATA\temp to protect C: drive and memory
        bytes_written = 0
        with open(temp_upload_path, "wb") as f_out:
            while chunk := await file.read(settings.UPLOAD_CHUNK_SIZE_BYTES):
                bytes_written += len(chunk)
                if bytes_written > settings.MAX_UPLOAD_SIZE_BYTES:
                    temp_upload_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Upload exceeds max permitted size of {settings.MAX_UPLOAD_SIZE_BYTES / (1024*1024):.0f}MB",
                    )
                f_out.write(chunk)

        # Atomic move across F: drive
        if save_path.exists():
            save_path.unlink()
        shutil.move(str(temp_upload_path), str(save_path))
    except HTTPException:
        temp_upload_path.unlink(missing_ok=True)
        raise
    except Exception as e:
        temp_upload_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file to storage: {str(e)}",
        )

    result = dataset_service.extract_and_validate(save_path)
    return result


@router.get("", response_model=list[DatasetSummary])
def list_all_datasets() -> list[DatasetSummary]:
    """Lists all previously ingested datasets with summary quality metrics."""
    return dataset_service.list_datasets()


@router.get("/{dataset_id}", response_model=DatasetValidationResult)
def get_dataset_details(dataset_id: str) -> DatasetValidationResult:
    """Retrieves full validation summary, timebase stats, and warnings for a specific dataset."""
    result = dataset_service.get_dataset(dataset_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset with ID '{dataset_id}' not found.",
        )
    return result


@router.get("/{dataset_id}/preview")
def get_dataset_preview(dataset_id: str):
    """Returns the first frame of the dataset for thumbnail verification."""
    result = dataset_service.get_dataset(dataset_id)
    if result is None or not result.first_frame_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Preview frame unavailable.")

    # Search in primary F: extracted directory first
    frame_path = settings.EXTRACTED_DIR / result.first_frame_path
    if not frame_path.exists() and settings.FALLBACK_DATA_DIR:
        # Check if it was an older dataset preserved on C:
        fallback_frame = settings.FALLBACK_DATA_DIR / "extracted" / result.first_frame_path
        if fallback_frame.exists():
            frame_path = fallback_frame

    if not frame_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Preview file missing on disk.")

    return FileResponse(frame_path, media_type="image/jpeg")


@router.delete("/{dataset_id:path}", response_model=dict)
def delete_dataset(
    dataset_id: str,
    force: bool = Query(False, description="Allow moving dataset used by active calibration profile to trash"),
) -> dict:
    """Safely moves the extracted dataset folder (and matching ZIP) to <DATA_ROOT>/trash/."""
    try:
        return dataset_service.move_dataset_to_trash(dataset_id, force=force)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except (PermissionError, RuntimeError) as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to move dataset '{dataset_id}' to trash: {str(e)}",
        )
