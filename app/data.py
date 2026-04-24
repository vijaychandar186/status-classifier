import json
from pathlib import Path

from loguru import logger

_DATA_DIR = Path(__file__).parent.parent / "data"


def load_dataset(data_dir: Path | None = None) -> list[dict[str, str]]:
    path = (data_dir or _DATA_DIR) / "dataset.json"
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    logger.debug("Loading dataset from {}", path)
    records: list[dict[str, str]] = json.loads(path.read_text(encoding="utf-8"))
    return records
