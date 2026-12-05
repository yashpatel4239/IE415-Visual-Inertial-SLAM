import os
import shutil
import tempfile
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings, settings
from backend.app.services.dataset_service import DatasetService, dataset_service


def _require_f_drive() -> None:
    if not Path(r"F:\\").exists() or not settings.storage_accessible:
        pytest.skip("F: drive storage is not mounted or not writable in this environment.")


def test_storage_paths_configured_to_f_drive():
    r"""Verify that default settings point to F:\IE415_DATA and its subdirectories."""
    _require_f_drive()
    assert str(settings.PRIMARY_DATA_DIR).lower() == r"f:\ie415_data"
    assert str(settings.UPLOAD_DIR).lower() == r"f:\ie415_data\uploads"
    assert str(settings.EXTRACTED_DIR).lower() == r"f:\ie415_data\extracted"
    assert str(settings.TEMP_DIR).lower() == r"f:\ie415_data\temp"
    assert settings.storage_accessible is True


def test_tempfile_configured_to_f_drive():
    r"""Verify that Python's tempfile module is pointed to F:\IE415_DATA\temp."""
    _require_f_drive()
    assert tempfile.tempdir is not None
    assert str(Path(tempfile.tempdir)).lower() == r"f:\ie415_data\temp"


def test_health_endpoint_reports_f_storage(test_client: TestClient):
    """Verify /health endpoint returns accurate storage configuration details."""
    _require_f_drive()
    resp = test_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "storage" in data
    assert r"f:\ie415_data\uploads" in data["storage"]["upload_dir"].lower()
    assert r"f:\ie415_data\extracted" in data["storage"]["extracted_dir"].lower()
    assert data["storage"]["storage_accessible"] is True


def test_safe_directory_creation_and_write_probe():
    """Verify ensure_directories creates dirs and runs write probe cleanly."""
    _require_f_drive()
    success = settings.ensure_directories()
    assert success is True
    assert settings.UPLOAD_DIR.exists()
    assert settings.EXTRACTED_DIR.exists()
    assert settings.TEMP_DIR.exists()


def test_error_handling_when_drive_unavailable(monkeypatch):
    """Verify clear error reporting when storage location cannot be created or accessed."""
    test_settings = Settings(
        PRIMARY_DATA_DIR=Path(r"Z:\NON_EXISTENT_DRIVE_12345\DATA"),
        UPLOAD_DIR=Path(r"Z:\NON_EXISTENT_DRIVE_12345\DATA\uploads"),
        EXTRACTED_DIR=Path(r"Z:\NON_EXISTENT_DRIVE_12345\DATA\extracted"),
        TEMP_DIR=Path(r"Z:\NON_EXISTENT_DRIVE_12345\DATA\temp"),
    )
    # Ensure fallback is not enabled
    monkeypatch.setenv("IE415_ALLOW_FALLBACK", "false")

    success = test_settings.ensure_directories()
    assert success is False
    assert test_settings.storage_accessible is False
    assert test_settings.storage_error_message is not None
    assert "unavailable or not writable" in test_settings.storage_error_message.lower()


def test_upload_api_stores_on_f_drive(test_client: TestClient, valid_dataset_zip: Path):
    r"""Verify that uploading a dataset writes to F:\IE415_DATA\uploads and extracts to F:\IE415_DATA\extracted."""
    _require_f_drive()
    dataset_id = "test_f_drive_storage"
    upload_filename = f"{dataset_id}.zip"

    with open(valid_dataset_zip, "rb") as f:
        resp = test_client.post(
            "/api/v1/datasets/upload",
            files={"file": (upload_filename, f, "application/zip")},
        )
    assert resp.status_code == 201

    # Verify the ZIP is on F: uploads
    uploaded_file = settings.UPLOAD_DIR / upload_filename
    assert uploaded_file.exists()

    # Verify the extracted folder is on F: extracted
    extracted_folder = settings.EXTRACTED_DIR / dataset_id
    assert extracted_folder.exists()
    assert (extracted_folder / "manifest.json").exists()
    assert (extracted_folder / "validation_summary.json").exists()

    # Clean up test artifact from F:
    try:
        uploaded_file.unlink(missing_ok=True)
        shutil.rmtree(extracted_folder, ignore_errors=True)
    except Exception:
        pass


def test_list_datasets_includes_pre_existing_c_datasets():
    """Verify that list_datasets non-destructively discovers pre-existing datasets on C:."""
    c_extracted = settings.FALLBACK_DATA_DIR / "extracted"
    summaries = dataset_service.list_datasets()
    assert isinstance(summaries, list)
    if (c_extracted / "valid_dataset" / "validation_summary.json").exists():
        assert any(s.dataset_id == "valid_dataset" for s in summaries)
