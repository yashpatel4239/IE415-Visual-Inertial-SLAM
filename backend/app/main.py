from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.core.config import settings
from backend.app.api.v1.router import api_router
from backend.app.api.v1.endpoints import datasets as datasets_endpoint

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="IE415 Visual-Inertial SLAM Processing Backend with Fiducial Anchoring.",
)

# Enable CORS for local workstation frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.API_V1_PREFIX)
app.add_api_route(
    "/api/datasets/{dataset_id:path}",
    datasets_endpoint.delete_dataset,
    methods=["DELETE"],
    tags=["datasets"],
    response_model=dict,
)


@app.get("/health", tags=["system"])
def health_check():
    """Healthcheck endpoint returning server status, Phase readiness, and storage info."""
    return {
        "status": "ONLINE",
        "phase": "PHASE_1_DATA_ACQUISITION_AND_INGESTION",
        "active_phase": "PHASE_3A_IMU_STATE_ESTIMATION",
        "version": settings.VERSION,
        "features": {
            "dataset_validation": True,
            "timebase_analysis": True,
            "jitter_profiling": True,
            "extrinsics_framework": True,
            "camera_calibration": True,
            "aruco_detection": True,
            "klt_feature_tracking": True,
            "imu_diagnostics": True,
            "imu_preintegration": True,
            "imu_dead_reckoning": True,
        },
        "storage": {
            "upload_dir": str(settings.UPLOAD_DIR),
            "extracted_dir": str(settings.EXTRACTED_DIR),
            "temp_dir": str(settings.TEMP_DIR),
            "storage_accessible": settings.storage_accessible,
            "using_fallback": settings.using_fallback,
        },
    }
