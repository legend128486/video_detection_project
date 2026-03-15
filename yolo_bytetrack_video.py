import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use YOLOv8 + ByteTrack to track objects in a local video."
    )
    parser.add_argument("--source", type=str, required=True, help="Input video path")
    parser.add_argument(
        "--output",
        type=str,
        default="output/track_result.mp4",
        help="Output video path",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Model name or model path",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack.yaml",
        help="Tracker config in Ultralytics, default: bytetrack.yaml",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold",
    )
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Inference device: 0 for first GPU, cpu for CPU",
    )
    parser.add_argument("--show", action="store_true", help="Show live window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    source_path = Path(args.source)
    if not source_path.exists():
        raise FileNotFoundError(f"Input video not found: {source_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {source_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to create output video: {output_path}")

    unique_track_ids = set()
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            source=frame,
            persist=True,
            tracker=args.tracker,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            verbose=False,
        )
        result = results[0]
        annotated = result.plot()

        if result.boxes is not None and result.boxes.id is not None:
            ids = result.boxes.id.int().cpu().tolist()
            unique_track_ids.update(ids)

        writer.write(annotated)
        frame_count += 1

        if args.show:
            cv2.imshow("YOLOv8 + ByteTrack", annotated)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    print(f"Done. Processed {frame_count} frames.")
    print(f"Unique track IDs observed: {len(unique_track_ids)}")
    print(f"Output saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
