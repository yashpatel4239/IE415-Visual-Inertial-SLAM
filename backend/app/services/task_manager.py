"""Per-dataset background task manager and concurrency lock for heavy SLAM compute jobs."""

from datetime import datetime, timezone
import threading
import traceback
from typing import Any, Callable, Dict, Optional, Tuple
import uuid


class DatasetBusyError(RuntimeError):
    """Raised when a heavy compute task is already active for a given dataset."""


class DatasetTaskManager:
    """Manages per-dataset concurrency locks and background job progress/results."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_by_dataset: Dict[str, Dict[str, Any]] = {}
        self._jobs: Dict[Tuple[str, str], Dict[str, Any]] = {}

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def try_acquire_dataset(self, dataset_id: str, job_type: str) -> Tuple[bool, Optional[str]]:
        """Attempts to acquire the exclusive compute lock for `dataset_id`."""
        with self._lock:
            existing = self._active_by_dataset.get(dataset_id)
            if existing is not None:
                msg = (
                    f"Dataset '{dataset_id}' is busy: {existing['job_type']} is currently running "
                    f"({existing.get('progress_pct', 0)}% - {existing.get('stage', 'WORKING')}). "
                    "Please wait until it completes."
                )
                return False, msg

            job_id = f"{job_type.lower()}_{uuid.uuid4().hex[:8]}"
            now = self._now_iso()
            state = {
                "job_id": job_id,
                "dataset_id": dataset_id,
                "job_type": job_type,
                "status": "RUNNING",
                "progress_pct": 1,
                "stage": "STARTING",
                "message": f"Starting {job_type.lower().replace('_', ' ')}...",
                "error": None,
                "result": None,
                "updated_at": now,
            }
            self._active_by_dataset[dataset_id] = state
            self._jobs[(dataset_id, job_type)] = state
            return True, None

    def release_dataset(self, dataset_id: str) -> None:
        """Releases the exclusive compute lock for `dataset_id`."""
        with self._lock:
            self._active_by_dataset.pop(dataset_id, None)

    def update_progress(self, dataset_id: str, job_type: str, progress_pct: int, stage: str, message: str) -> None:
        """Updates progress percentage, stage, and status message for an active job."""
        clamped = max(0, min(100, int(progress_pct)))
        with self._lock:
            job = self._jobs.get((dataset_id, job_type))
            if job is not None and job.get("status") == "RUNNING":
                job["progress_pct"] = clamped
                job["stage"] = stage
                job["message"] = message
                job["updated_at"] = self._now_iso()

    def mark_completed(self, dataset_id: str, job_type: str, result: Any) -> None:
        """Marks an active job as completed with its serialized/object result."""
        serialized = result.model_dump() if hasattr(result, "model_dump") else result
        with self._lock:
            job = self._jobs.get((dataset_id, job_type))
            if job is not None:
                job["status"] = "COMPLETED"
                job["progress_pct"] = 100
                job["stage"] = "COMPLETED"
                job["message"] = f"{job_type} completed successfully."
                job["error"] = None
                job["result"] = serialized
                job["updated_at"] = self._now_iso()

    def mark_failed(self, dataset_id: str, job_type: str, error_msg: str) -> None:
        """Marks an active job as failed with a diagnostic error message."""
        with self._lock:
            job = self._jobs.get((dataset_id, job_type))
            if job is not None:
                job["status"] = "FAILED"
                job["stage"] = "FAILED"
                job["message"] = error_msg
                job["error"] = error_msg
                job["updated_at"] = self._now_iso()

    def start_background_job(
        self,
        dataset_id: str,
        job_type: str,
        fn: Callable[[Callable[[int, str, str], None]], Any],
        on_success: Optional[Callable[[Any], None]] = None,
    ) -> Dict[str, Any]:
        """Acquires the dataset lock and launches `fn` in a background daemon thread."""
        acquired, busy_msg = self.try_acquire_dataset(dataset_id, job_type)
        if not acquired:
            raise DatasetBusyError(busy_msg or f"Dataset '{dataset_id}' is busy.")

        def _progress_cb(pct: int, stage: str, msg: str) -> None:
            self.update_progress(dataset_id, job_type, pct, stage, msg)

        def _runner() -> None:
            try:
                res = fn(_progress_cb)
                if on_success is not None:
                    on_success(res)
                self.mark_completed(dataset_id, job_type, res)
            except Exception as exc:
                err_detail = str(exc).strip() or exc.__class__.__name__
                self.mark_failed(dataset_id, job_type, f"{err_detail}")
                traceback.print_exc()
            finally:
                self.release_dataset(dataset_id)

        thread = threading.Thread(
            target=_runner,
            name=f"slam-{job_type.lower()}-{dataset_id}",
            daemon=True,
        )
        thread.start()

        with self._lock:
            return dict(self._jobs[(dataset_id, job_type)])

    def get_job_status(self, dataset_id: str, job_type: str) -> Dict[str, Any]:
        """Returns the current job state (or IDLE if no job has run yet)."""
        with self._lock:
            job = self._jobs.get((dataset_id, job_type))
            if job is None:
                return {
                    "job_id": None,
                    "dataset_id": dataset_id,
                    "job_type": job_type,
                    "status": "IDLE",
                    "progress_pct": 0,
                    "stage": "IDLE",
                    "message": "No active or recent job.",
                    "error": None,
                    "result": None,
                    "updated_at": self._now_iso(),
                }
            return dict(job)

    def clear_dataset_jobs(self, dataset_id: str) -> None:
        """Removes all cached job entries for `dataset_id`."""
        with self._lock:
            keys_to_remove = [k for k in self._jobs if k[0] == dataset_id]
            for k in keys_to_remove:
                self._jobs.pop(k, None)


dataset_task_manager = DatasetTaskManager()
