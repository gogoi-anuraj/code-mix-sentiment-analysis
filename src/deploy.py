"""Build the Hugging Face Space folder for the app (used by notebook 09).

The Space is a Docker Space running Streamlit (Hugging Face's Streamlit SDK option is
deprecated in favour of the Docker template). It contains only code, config and a few
result figures; the models are downloaded from the Hub when the app starts.
"""

from __future__ import annotations

import shutil
from pathlib import Path

SPACE_FIGURES = ["part7_all_models_val.png", "part7_calibration.png", "part8a_transliteration.png",
                 "part8a_zero_shot.png", "part8b_robustness.png", "part8b_efficiency.png"]
SPACE_RESULTS = ["part8b_summary.json"]
APP_PACKAGES = ["transformers", "tokenizers", "scikit-learn", "numpy", "pandas", "ctranslate2", "emoji",
                "wordfreq", "huggingface_hub"]
UI_PACKAGES = ["streamlit==1.68.0", "plotly==7.2.0", "pyyaml", "ftfy", "joblib"]


def space_requirements(versions: dict) -> str:
    """Pinned to the versions the models were saved with (torch is installed separately, CPU-only)."""
    lines = [f"{p}=={versions[p]}" if p in versions else p for p in APP_PACKAGES]
    return "\n".join(lines + UI_PACKAGES) + "\n"


def build_space(out: Path, root: Path, versions: dict, results_dir: Path, github_user: str = "",
                github_repo: str = "") -> Path:
    """Write a ready-to-upload Space folder: Dockerfile, README, requirements, app/, src/, configs/, results/."""
    out, root = Path(out), Path(root)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(root / "app", out / "app", ignore=ignore)
    shutil.copytree(root / "src", out / "src", ignore=ignore)
    (out / "configs").mkdir()
    shutil.copy(root / "configs" / "config.yaml", out / "configs" / "config.yaml")
    (out / "results" / "figures").mkdir(parents=True)
    for name in SPACE_FIGURES:
        if (Path(results_dir) / "figures" / name).exists():
            shutil.copy(Path(results_dir) / "figures" / name, out / "results" / "figures" / name)
    for name in SPACE_RESULTS:
        if (Path(results_dir) / name).exists():
            shutil.copy(Path(results_dir) / name, out / "results" / name)
    docker = (root / "deploy" / "Dockerfile.template").read_text(encoding="utf-8")
    (out / "Dockerfile").write_text(docker.replace("{python}", versions.get("python", "3.11"))
                                    .replace("{torch}", versions["torch"]), encoding="utf-8")
    readme = (root / "deploy" / "README_space.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(readme.replace("{github_user}", github_user).replace("{github_repo}", github_repo), encoding="utf-8")
    (out / "requirements.txt").write_text(space_requirements(versions), encoding="utf-8")
    return out
