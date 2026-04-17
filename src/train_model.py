from __future__ import annotations

import os
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKDIR = Path("/kaggle/working")
BASE_DIR = Path("/kaggle/input")
DATA_YAML = WORKDIR / "my_data.yaml"
TRAIN_PROJECT = WORKDIR / "smart_trash_project"
TRAIN_RUN_NAME = "train_run"
BEST_WEIGHTS_SOURCE = TRAIN_PROJECT / TRAIN_RUN_NAME / "weights" / "best.pt"
BEST_WEIGHTS_DESTINATION = PROJECT_ROOT / "models" / "best.pt"
DEFAULT_NAMES = {
    0: "Cardboard",
    1: "Glass",
    2: "Metal",
    3: "Paper",
    4: "Plastic",
    5: "Trash",
}


def find_dataset_paths(base_dir: Path) -> tuple[Path, Path]:
    for root, dirs, _files in os.walk(base_dir):
        root_path = Path(root)

        if "train" in dirs and "valid" in dirs:
            return root_path / "train" / "images", root_path / "valid" / "images"

        if "train" in dirs and "test" in dirs:
            return root_path / "train" / "images", root_path / "test" / "images"

    raise FileNotFoundError("Пути к train/valid или train/test не найдены")


def write_data_config(train_path: Path, val_path: Path) -> Path:
    WORKDIR.mkdir(parents=True, exist_ok=True)

    config = {
        "path": str(WORKDIR),
        "train": str(train_path),
        "val": str(val_path),
        "names": DEFAULT_NAMES,
    }

    with DATA_YAML.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)

    return DATA_YAML


def copy_best_weights() -> None:
    if not BEST_WEIGHTS_SOURCE.exists():
        print("best.pt не найден. Проверьте папку обучения вручную.")
        return

    BEST_WEIGHTS_DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(BEST_WEIGHTS_SOURCE, BEST_WEIGHTS_DESTINATION)
    print(f"Лучший вес сохранен в: {BEST_WEIGHTS_DESTINATION}")


def main() -> None:
    train_path, val_path = find_dataset_paths(BASE_DIR)
    data_yaml = write_data_config(train_path, val_path)

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml),
        epochs=10,
        imgsz=640,
        batch=16,
        project=str(TRAIN_PROJECT),
        name=TRAIN_RUN_NAME,
    )

    copy_best_weights()


if __name__ == "__main__":
    main()
