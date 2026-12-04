from fastapi import APIRouter
from backend.app.api.v1.endpoints import datasets, calibration, vision, imu, mapping, fusion, evaluation

api_router = APIRouter()
api_router.include_router(datasets.router, prefix="/datasets", tags=["datasets"])
api_router.include_router(calibration.router, prefix="/calibration", tags=["calibration"])
api_router.include_router(vision.router, prefix="/vision", tags=["vision"])
api_router.include_router(imu.router, prefix="/imu", tags=["imu"])
api_router.include_router(mapping.router, prefix="/mapping", tags=["mapping"])
api_router.include_router(fusion.router, prefix="/fusion", tags=["fusion"])
api_router.include_router(evaluation.router, prefix="/evaluation", tags=["evaluation"])
