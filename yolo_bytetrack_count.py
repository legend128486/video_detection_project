import argparse
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def parse_pair(text: str) -> tuple[int, int]:
    x_str, y_str = text.split(",")
    return int(x_str.strip()), int(y_str.strip())


def parse_line(text: str) -> tuple[tuple[int, int], tuple[int, int]]:
    p1_str, p2_str = text.split(";")
    return parse_pair(p1_str), parse_pair(p2_str)


def parse_polygon(text: str) -> list[tuple[int, int]]:
    pts = [parse_pair(item) for item in text.split(";")]
    if len(pts) < 3:
        raise ValueError("Polygon needs at least 3 points, e.g. 100,100;500,100;500,400")
    return pts


def side_of_line(point: tuple[int, int], p1: tuple[int, int], p2: tuple[int, int]) -> float:
    # Cross product sign tells which side of the directed line the point lies on.
    x, y = point
    x1, y1 = p1
    x2, y2 = p2
    return (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)


def point_in_polygon(point: tuple[int, int], polygon: list[tuple[int, int]]) -> bool:
    contour = np.array(polygon, dtype=np.int32)
    return cv2.pointPolygonTest(contour, point, False) >= 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLOv8 + ByteTrack with line crossing and zone counting."
    )
    parser.add_argument("--source", type=str, required=True, help="Input video path")
    parser.add_argument(
        "--output",
        type=str,
        default="output/track_count_result.mp4",
        help="Output video path",
    )
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model")
    parser.add_argument("--tracker", type=str, default="bytetrack.yaml", help="Tracker config")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Inference device: 0 for first GPU, cpu for CPU",
    )
    parser.add_argument(
        "--trail-len",
        type=int,
        default=30,
        help="Track trail length",
    )
    parser.add_argument(
        "--count-class",
        type=int,
        default=-1,
        help="Only count this class id. -1 means count all classes.",
    )
    parser.add_argument(
        "--line-margin",
        type=int,
        default=8,
        help="Dead zone (pixels) around line to reduce jitter near boundary",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["line", "zone", "both"],
        help="Counting mode: line / zone / both",
    )
    parser.add_argument(
        "--line",
        type=str,
        default="",
        help="Line format: x1,y1;x2,y2 (default uses image center vertical line)",
    )
    parser.add_argument(
        "--zone",
        type=str,
        default="",
        help="Polygon format: x1,y1;x2,y2;x3,y3;... (default uses center rectangle)",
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

    if args.line:
        line_p1, line_p2 = parse_line(args.line)
    else:
        line_p1, line_p2 = (width // 2, 0), (width // 2, height)

    if args.zone:
        zone_polygon = parse_polygon(args.zone)
    else:
        zone_polygon = [
            (width // 4, height // 4),
            (width * 3 // 4, height // 4),
            (width * 3 // 4, height * 3 // 4),
            (width // 4, height * 3 // 4),
        ]

    track_history: dict[int, deque[tuple[int, int]]] = defaultdict(
        lambda: deque(maxlen=args.trail_len)
    )
    last_side_sign: dict[int, int] = {}
    line_in_count = 0
    line_out_count = 0
    frame_count = 0
    class_seen_count: dict[int, int] = defaultdict(int)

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

        zone_ids_in_frame = set()

        if result.boxes is not None and result.boxes.id is not None:
            boxes_xyxy = result.boxes.xyxy.int().cpu().tolist()
            track_ids = result.boxes.id.int().cpu().tolist()
            class_ids = result.boxes.cls.int().cpu().tolist()

            for box, track_id, class_id in zip(boxes_xyxy, track_ids, class_ids):
                class_seen_count[class_id] += 1
                if args.count_class != -1 and class_id != args.count_class:
                    continue

                x1, y1, x2, y2 = box
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                center = (cx, cy)

                track_history[track_id].append(center)

                points = list(track_history[track_id])
                for i in range(1, len(points)):
                    cv2.line(annotated, points[i - 1], points[i], (0, 255, 255), 2)

                if args.mode in ("line", "both"):
                    side_value = side_of_line(center, line_p1, line_p2)
                    if side_value > args.line_margin:
                        curr_sign = 1
                    elif side_value < -args.line_margin:
                        curr_sign = -1
                    else:
                        curr_sign = 0

                    prev_sign = last_side_sign.get(track_id, 0)
                    if prev_sign != 0 and curr_sign != 0 and prev_sign != curr_sign:
                        if prev_sign < curr_sign:
                            line_in_count += 1
                        else:
                            line_out_count += 1
                    if curr_sign != 0:
                        last_side_sign[track_id] = curr_sign

                if args.mode in ("zone", "both"):
                    if point_in_polygon(center, zone_polygon):
                        zone_ids_in_frame.add(track_id)

        if args.mode in ("line", "both"):
            cv2.line(annotated, line_p1, line_p2, (0, 0, 255), 2)
            cv2.putText(
                annotated,
                f"Line IN: {line_in_count}  OUT: {line_out_count}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )

        if args.mode in ("zone", "both"):
            zone_np = np.array(zone_polygon, dtype=np.int32)
            cv2.polylines(annotated, [zone_np], isClosed=True, color=(255, 0, 0), thickness=2)
            cv2.putText(
                annotated,
                f"Zone Count: {len(zone_ids_in_frame)}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 0, 0),
                2,
            )

        writer.write(annotated)
        frame_count += 1

        if args.show:
            cv2.imshow("YOLOv8 + ByteTrack + Counting", annotated)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    print(f"Done. Processed {frame_count} frames.")
    print(f"Line IN count: {line_in_count}")
    print(f"Line OUT count: {line_out_count}")
    if class_seen_count:
        class_text = ", ".join(
            [f"class {k}: {v}" for k, v in sorted(class_seen_count.items(), key=lambda x: x[0])]
        )
        print(f"Detected class histogram (frame boxes): {class_text}")
    print(f"Output saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
