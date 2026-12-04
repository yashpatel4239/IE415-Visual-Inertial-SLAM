"""
IE415 Visual-Inertial SLAM — Backend dev server entry point.

Run from the project root directory:
    python backend/run_server.py

Or equivalently:
    python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "backend.app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=["backend"],
        log_level="info",
    )

