"""Entry point: run the FastAPI control plane."""
from __future__ import annotations

import sys

import uvicorn

from fabric_defect.config import get_settings
from fabric_defect.logging_setup import setup_logging


def main() -> int:
    setup_logging()
    settings = get_settings()
    uvicorn.run(
        "fabric_defect.api.app:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
