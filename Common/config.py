import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "config.json"


def get_config_path(explicit_path: Optional[str] = None) -> Path:
    if explicit_path:
        return Path(explicit_path).expanduser().resolve()

    env_path = os.getenv("ZPL_CONFIG")
    if env_path:
        return Path(env_path).expanduser().resolve()

    return DEFAULT_CONFIG_FILE


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    cfg_path = get_config_path(path)
    if not cfg_path.is_file():
        return {}

    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception:
        return {}
