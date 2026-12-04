import os
import tempfile
from pathlib import Path
from pydantic import BaseModel, Field


class Settings(BaseModel):
    PROJECT_NAME: str = "IE415 Visual-Inertial SLAM"
    VERSION: str = "0.1.0"
    API_V1_PREFIX: str = "/api/v1"

    # Base workspace directory (on C: drive)
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent.parent

    # Storage settings
    # Primary storage is configured on F:\IE415_DATA to prevent C: drive exhaustion.
    PRIMARY_DATA_DIR: Path = Path(os.getenv("IE415_DATA_DIR", r"F:\IE415_DATA"))
    FALLBACK_DATA_DIR: Path = BASE_DIR / "datasets"

    # Active dataset directories (default to F: storage)
    DATA_DIR: Path = Path(os.getenv("IE415_DATA_DIR", r"F:\IE415_DATA"))
    UPLOAD_DIR: Path = Path(os.getenv("IE415_UPLOAD_DIR", r"F:\IE415_DATA\uploads"))
    EXTRACTED_DIR: Path = Path(os.getenv("IE415_EXTRACTED_DIR", r"F:\IE415_DATA\extracted"))
    TEMP_DIR: Path = Path(os.getenv("IE415_TEMP_DIR", r"F:\IE415_DATA\temp"))
    CALIBRATION_DIR: Path = Path(os.getenv("IE415_CALIB_DIR", r"F:\IE415_DATA\calibration"))

    # Drive availability and error status
    storage_accessible: bool = True
    storage_error_message: str | None = None
    using_fallback: bool = False

    # Upload and stream limits
    MAX_UPLOAD_SIZE_BYTES: int = 1024 * 1024 * 1024  # 1 GB
    UPLOAD_CHUNK_SIZE_BYTES: int = 1024 * 1024  # 1 MB streaming chunk
    MIN_IMAGE_RESOLUTION: tuple[int, int] = (640, 480)
    SUPPORTED_RESOLUTIONS: list[tuple[int, int]] = [
        (1920, 1440),  # Native 4:3 high-resolution sensor output (OPPO CPH2603)
        (1920, 1080),  # 16:9 standard video stream
        (1280, 720),
        (640, 480),
    ]

    # Monotonic tolerance: strictly positive delta required (ns)
    MIN_TIMESTAMP_DELTA_NS: int = 1

    # Jitter threshold for warnings (ms)
    MAX_ACCEPTABLE_JITTER_MS: float = 10.0

    def ensure_directories(self) -> bool:
        r"""Safely verifies and creates storage directories on the primary F: drive.
        
        Performs a write probe to verify drive writability and accessibility.
        If F: is unmounted or read-only, sets clear error messages and
        falls back to workspace datasets directory only if IE415_ALLOW_FALLBACK=true.
        Also configures tempfile.tempdir to F:\IE415_DATA\temp to keep temporary files off C:.
        """
        self.storage_accessible = False
        self.storage_error_message = None

        # Attempt to initialize primary storage on F:
        try:
            self.PRIMARY_DATA_DIR.mkdir(parents=True, exist_ok=True)
            self.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            self.EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
            self.TEMP_DIR.mkdir(parents=True, exist_ok=True)
            self.CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)

            # Write probe to verify write permissions on F:
            probe = self.TEMP_DIR / f".write_probe_{os.getpid()}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)

            self.DATA_DIR = self.PRIMARY_DATA_DIR
            self.storage_accessible = True
            self.storage_error_message = None
            self.using_fallback = False

            # Configure tempfile to use F:\IE415_DATA\temp so temporary files don't fill C:
            tempfile.tempdir = str(self.TEMP_DIR)
            return True
        except Exception as e:
            err_msg = (
                f"Storage location on F: drive ({self.PRIMARY_DATA_DIR}) is unavailable or not writable: {str(e)}. "
                f"Please ensure drive F: is connected and writable."
            )
            self.storage_error_message = err_msg

            # Check if fallback to C: datasets directory is explicitly permitted
            if os.getenv("IE415_ALLOW_FALLBACK", "false").lower() in ("true", "1", "yes"):
                try:
                    fallback_uploads = self.FALLBACK_DATA_DIR / "uploads"
                    fallback_extracted = self.FALLBACK_DATA_DIR / "extracted"
                    fallback_temp = self.FALLBACK_DATA_DIR / "temp"

                    fallback_uploads.mkdir(parents=True, exist_ok=True)
                    fallback_extracted.mkdir(parents=True, exist_ok=True)
                    fallback_temp.mkdir(parents=True, exist_ok=True)

                    self.DATA_DIR = self.FALLBACK_DATA_DIR
                    self.UPLOAD_DIR = fallback_uploads
                    self.EXTRACTED_DIR = fallback_extracted
                    self.TEMP_DIR = fallback_temp
                    self.using_fallback = True
                    self.storage_accessible = True
                    return True
                except Exception:
                    pass

            return False


settings = Settings()
settings.ensure_directories()
