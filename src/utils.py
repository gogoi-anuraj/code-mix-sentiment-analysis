"""Shared helpers: configuration, reproducibility, device and environment checks.

Every notebook and script starts with:

    from src.utils import load_config, set_seed, get_device
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    device = get_device()
"""

from __future__ import annotations

import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import yaml

ON_KAGGLE = Path("/kaggle/working").exists()


def project_root() -> Path:
    """Repository root (the folder that holds configs/ and src/)."""
    return Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    """Load config.yaml and turn every entry under `paths` into an absolute Path.

    Missing directories are created, so later code can save files without checks.
    """
    path = Path(path) if path else project_root() / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = project_root()
    resolved = {}
    for key, rel in cfg.get("paths", {}).items():
        p = (root / rel).resolve()
        # Entries ending in a file extension are files: create their parent folder.
        (p.parent if p.suffix else p).mkdir(parents=True, exist_ok=True)
        resolved[key] = p
    cfg["paths"] = resolved
    return cfg


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch so runs can be repeated.

    `deterministic=True` makes cuDNN choose deterministic kernels. That can be
    slightly slower; turn it off only when speed matters more than exact repeats.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
    except ImportError:
        pass


def get_device():
    """Return the GPU if one is available, else the CPU."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_environment() -> dict:
    """Collect versions and hardware details worth recording with every result."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "on_kaggle": ON_KAGGLE,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_count"] = torch.cuda.device_count()
            info["gpu_name"] = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info(0)
            info["gpu_memory_gb"] = round(total / 1024**3, 1)
    except ImportError:
        info["torch"] = "not installed"

    for name in ("transformers", "sklearn", "pandas", "numpy", "emoji", "ctranslate2"):
        try:
            module = __import__(name)
            info[name] = getattr(module, "__version__", "installed")
        except ImportError:
            info[name] = "MISSING"
    return info


def hf_token() -> str | None:
    """Hugging Face token from a Kaggle secret named HF_TOKEN, or the HF_TOKEN environment variable."""
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return os.environ.get("HF_TOKEN")
