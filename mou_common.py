from __future__ import annotations

import sys
import subprocess
import pkgutil
import random
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch


def in_colab() -> bool:
    return "google.colab" in sys.modules


def ensure_package(import_name: str, pip_name: Optional[str] = None) -> None:
    """Install a package into the current environment if import fails.

    This keeps notebooks runnable in Colab without requiring the user to pre-install
    dependencies. In a local environment, prefer installing via requirements.txt.
    """
    if pkgutil.find_loader(import_name) is not None:
        return
    name = pip_name or import_name
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", name])


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def artifact_dir(name: str) -> Path:
    out = Path("artifacts") / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def torch_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"
