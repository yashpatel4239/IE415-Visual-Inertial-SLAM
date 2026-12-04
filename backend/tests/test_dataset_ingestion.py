from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.services.dataset_service import dataset_service


def test_health_endpoint(test_client: TestClient):
    resp = test_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ONLINE"
    assert data["phase"] == "PHASE_1_DATA_ACQUISITION_AND_INGESTION"


def test_valid_dataset_extraction_and_validation(valid_dataset_zip: Path):
    result = dataset_service.extract_and_validate(valid_dataset_zip)

    assert result.is_valid is True
    assert len(result.errors) == 0
    assert result.device.market_name == "OPPO F25 Pro"
    assert result.camera_stats.sample_count == 10
    assert result.camera_stats.is_strictly_monotonic is True
    assert result.camera_settings.achieved_resolution == [1920, 1080]
    assert result.accel_stats.sample_count == 60
    assert result.accel_stats.is_strictly_monotonic is True
    assert result.gyro_stats.sample_count == 60
    assert result.clock_domain_status == "MATCHED_MONOTONIC"
    assert result.extrinsics.status == "UNVERIFIED"


def test_non_monotonic_dataset_rejection(non_monotonic_dataset_zip: Path):
    result = dataset_service.extract_and_validate(non_monotonic_dataset_zip)

    assert result.is_valid is False
    assert any("non-monotonic" in err.lower() for err in result.errors)


def test_upload_api_workflow(test_client: TestClient, valid_dataset_zip: Path):
    with open(valid_dataset_zip, "rb") as f:
        resp = test_client.post(
            "/api/v1/datasets/upload",
            files={"file": ("valid_dataset.zip", f, "application/zip")},
        )
    assert resp.status_code == 201
    data = resp.json()
    assert data["is_valid"] is True
    assert data["camera_stats"]["sample_count"] == 10

    # Test listing
    list_resp = test_client.get("/api/v1/datasets")
    assert list_resp.status_code == 200
    summaries = list_resp.json()
    assert len(summaries) >= 1
    assert any(s["dataset_id"] == "valid_dataset" for s in summaries)

    # Test detail
    detail_resp = test_client.get("/api/v1/datasets/valid_dataset")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["dataset_id"] == "valid_dataset"

