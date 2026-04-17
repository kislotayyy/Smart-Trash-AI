from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
DEFAULT_CONFIDENCE = 0.4
WINDOW_TITLE = "Smart Trash AI"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time household waste detection with YOLOv8 and OpenCV."
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to YOLO weights file.",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or video file path.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="Minimum confidence threshold for detections.",
    )
    return parser


def resolve_source(source: str) -> int | str:
    return int(source) if source.isdigit() else source


def run_demo(model_path: Path, source: int | str, confidence: float) -> None:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(model_path)
    capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    print("Starting Smart Trash AI demo. Press 'q' to exit.")

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            results = model(frame, stream=True, conf=confidence, verbose=False)
            for result in results:
                annotated_frame = result.plot()
                cv2.imshow(WINDOW_TITLE, annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        print("Demo finished.")


def main() -> None:
    args = build_parser().parse_args()

    try:
        run_demo(
            model_path=Path(args.model),
            source=resolve_source(args.source),
            confidence=args.confidence,
        )
    except Exception as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
