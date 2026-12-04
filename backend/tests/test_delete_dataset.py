import json
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.dataset_service import DatasetService
from backend.app.services.es_ekf_service import _extrinsic_cache
from backend.app.services.extrinsic_calibration_service import _extrinsic_result_cache
from backend.app.services.mapping_service import _mapping_r_cb_cache, _room_map_cache
from backend.app.api.v1.endpoints.mapping import _map_cache
from backend.app.api.v1.endpoints.fusion import _fusion_cache
from backend.app.api.v1.endpoints.evaluation import _eval_cache


client = TestClient(app)


def _make_dummy_dataset(extracted_dir: Path, upload_dir: Path, dataset_id: str, with_zip: bool = True) -> Path:
    ds_dir = extracted_dir / dataset_id
    ds_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset_id": dataset_id,
        "is_valid": True,
        "device": {},
        "camera_settings": {"target_resolution": [1920, 1440], "target_fps": 30.0},
        "sensor_settings": {"accel_requested_hz": 200.0, "gyro_requested_hz": 200.0},
        "extrinsics": {"status": "UNVERIFIED"},
        "camera_stats": {
            "sample_count": 10,
            "duration_seconds": 1.0,
            "mean_rate_hz": 30.0,
            "median_interval_ms": 33.3,
            "min_interval_ms": 33.0,
            "max_interval_ms": 34.0,
            "jitter_std_ms": 0.1,
            "dropped_or_delayed_count": 0,
            "is_strictly_monotonic": True,
            "negative_step_count": 0,
        },
        "accel_stats": {
            "sample_count": 200,
            "duration_seconds": 1.0,
            "mean_rate_hz": 200.0,
            "median_interval_ms": 5.0,
            "min_interval_ms": 4.9,
            "max_interval_ms": 5.1,
            "jitter_std_ms": 0.05,
            "dropped_or_delayed_count": 0,
            "is_strictly_monotonic": True,
            "negative_step_count": 0,
        },
        "gyro_stats": {
            "sample_count": 200,
            "duration_seconds": 1.0,
            "mean_rate_hz": 200.0,
            "median_interval_ms": 5.0,
            "min_interval_ms": 4.9,
            "max_interval_ms": 5.1,
            "jitter_std_ms": 0.05,
            "dropped_or_delayed_count": 0,
            "is_strictly_monotonic": True,
            "negative_step_count": 0,
        },
        "clock_domain_status": "ALIGNED",
        "estimated_clock_offset_ns": 0,
        "offset_uncertainty_ns": 0.0,
        "drift_rate_ppm": 0.0,
        "warnings": [],
        "errors": [],
        "preview_frame_count": 10,
        "first_frame_path": None,
    }
    (ds_dir / "validation_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    if with_zip:
        upload_dir.mkdir(parents=True, exist_ok=True)
        (upload_dir / f"{dataset_id}.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    return ds_dir


def test_delete_moves_dataset_and_zip_to_trash_and_clears_caches(tmp_path: Path):
    upload_dir = tmp_path / "uploads"
    extracted_dir = tmp_path / "extracted"
    temp_dir = tmp_path / "temp"
    svc = DatasetService(upload_dir=upload_dir, extracted_dir=extracted_dir, temp_dir=temp_dir)

    ds_id = "dataset_20261204_test_move"
    _make_dummy_dataset(extracted_dir, upload_dir, ds_id, with_zip=True)
    assert ds_id in [d.dataset_id for d in svc.list_datasets()]

    # Seed every in-memory cache for this dataset (plus an unrelated one that must survive)
    _map_cache[ds_id] = "dummy_map"  # type: ignore[assignment]
    _fusion_cache[ds_id] = "dummy_fusion"  # type: ignore[assignment]
    _eval_cache[ds_id] = "dummy_eval"  # type: ignore[assignment]
    _room_map_cache[(ds_id, 0, 0.1, 3.0, 5, None)] = "dummy_rm"  # type: ignore[assignment]
    _mapping_r_cb_cache[ds_id] = np.eye(3)
    _extrinsic_cache[ds_id] = (np.eye(3), "CANDIDATE_PENDING_REVIEW")
    _extrinsic_result_cache[(ds_id, "c1", 100)] = "dummy_ext"  # type: ignore[assignment]

    other_id = "other_dataset_untouched"
    _map_cache[other_id] = "keep_me"  # type: ignore[assignment]

    with patch("backend.app.api.v1.endpoints.datasets.dataset_service", svc), \
         patch("backend.app.services.calibration_service.calibration_service.get_active_calibration", return_value=None):
        resp = client.delete(f"/api/datasets/{ds_id}")

    assert resp.status_code == 200
    body = resp.json()
    assert body["deleted"] == ds_id
    moved_path = Path(body["moved_to"])
    assert moved_path.exists() and moved_path.is_dir()
    assert moved_path.parent == tmp_path / "trash"
    assert moved_path.name.startswith(f"{ds_id}_")
    assert not (extracted_dir / ds_id).exists()

    # Uploaded ZIP also moved to trash
    assert not (upload_dir / f"{ds_id}.zip").exists()
    assert body["moved_zip_to"] is not None
    assert Path(body["moved_zip_to"]).exists()

    # Disappeared from list immediately & caches cleared
    assert ds_id not in [d.dataset_id for d in svc.list_datasets()]
    assert ds_id not in _map_cache
    assert ds_id not in _fusion_cache
    assert ds_id not in _eval_cache
    assert all(k[0] != ds_id for k in _room_map_cache)
    assert ds_id not in _mapping_r_cb_cache
    assert ds_id not in _extrinsic_cache
    assert all(k[0] != ds_id for k in _extrinsic_result_cache)
    assert _map_cache.pop(other_id, None) == "keep_me"


def test_delete_rejects_path_traversal_with_400(tmp_path: Path):
    svc = DatasetService(
        upload_dir=tmp_path / "uploads",
        extracted_dir=tmp_path / "extracted",
        temp_dir=tmp_path / "temp",
    )
    with patch("backend.app.api.v1.endpoints.datasets.dataset_service", svc):
        for bad_id in ("..%2Fetc", "sub%2Fdir", "bad!name", "a/b", "..%5Csecret"):
            resp = client.delete(f"/api/datasets/{bad_id}")
            assert resp.status_code == 400, f"Expected 400 for {bad_id}, got {resp.status_code}"

    # Direct validator check for dot / dotdot names
    for raw_bad in (".", "..", "../foo", "foo/bar", "foo\\bar", "bad$id"):
        with pytest.raises(ValueError):
            svc.resolve_safe_dataset_dir(raw_bad)


def test_delete_nonexistent_returns_404(tmp_path: Path):
    svc = DatasetService(
        upload_dir=tmp_path / "uploads",
        extracted_dir=tmp_path / "extracted",
        temp_dir=tmp_path / "temp",
    )
    with patch("backend.app.api.v1.endpoints.datasets.dataset_service", svc):
        resp = client.delete("/api/datasets/dataset_does_not_exist_999")
    assert resp.status_code == 404


def test_delete_active_calibration_dataset_requires_force(tmp_path: Path):
    upload_dir = tmp_path / "uploads"
    extracted_dir = tmp_path / "extracted"
    svc = DatasetService(upload_dir=upload_dir, extracted_dir=extracted_dir, temp_dir=tmp_path / "temp")

    ds_id = "dataset_20261203_115804"
    _make_dummy_dataset(extracted_dir, upload_dir, ds_id, with_zip=False)

    fake_calib = SimpleNamespace(
        calibration_id=f"calib_{ds_id}_1920x1440",
        dataset_id=ds_id,
    )

    with patch("backend.app.api.v1.endpoints.datasets.dataset_service", svc), \
         patch("backend.app.services.calibration_service.calibration_service.get_active_calibration", return_value=fake_calib):
        resp_blocked = client.delete(f"/api/datasets/{ds_id}")
        assert resp_blocked.status_code == 409
        assert "active calibration" in resp_blocked.json()["detail"].lower()
        assert (extracted_dir / ds_id).exists()

        resp_forced = client.delete(f"/api/datasets/{ds_id}?force=true")
        assert resp_forced.status_code == 200
        assert not (extracted_dir / ds_id).exists()
        assert Path(resp_forced.json()["moved_to"]).exists()
