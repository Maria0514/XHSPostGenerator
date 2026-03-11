from __future__ import annotations

from pathlib import Path

import spoil
from loguru import logger


def get_tianji_package_path() -> Path:
    """Return repository root path for local runtime."""
    package_root = Path(spoil.__file__).parent.parent
    if not (package_root / ".gitignore").exists():
        package_root = Path.cwd()

    required = [".gitignore", "spoil", "run"]
    if not all((package_root / item).exists() for item in required):
        raise FileNotFoundError(
            "Repository root not found. Please run from project root or reinstall with `pip install -e .`."
        )

    logger.info("Initialized package root: {}", str(package_root))
    return package_root


TIANJI_PATH = get_tianji_package_path()
