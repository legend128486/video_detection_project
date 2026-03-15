import argparse
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use YOLOv8 + ByteTrack to track objects in local video."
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
        help="YOLOv8 model name or local model path",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument(
        "--classes",
        type=str,
        default="0",
        help="Class filter, e.g. '0' for person, '0,2' for person+car, '-1' for all",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack.yaml",
        help="Tracker config name, default bytetrack.yaml",
    )
    parser.add_argument(
        "--min-track-frames",
        type=int,
        default=5,
        help="Minimum frames a track must survive before it is shown/count as valid",
    )
    parser.add_argument(
        "--trail-len",
        type=int,
        default=30,
        help="How many recent center points to keep for each track",
    )
    parser.add_argument(
        "--line",
        type=str,
        default="",
        help="Counting line format: x1,y1;x2,y2. Default is a vertical center line.",
    )
    parser.add_argument(
        "--line-margin",
        type=int,
        default=8,
        help="Dead zone (pixels) around counting line to reduce jitter",
    )
    parser.add_argument(
        "--zone",
        type=str,
        default="",
        help="Zone polygon: x1,y1;x2,y2;x3,y3;... Default is center rectangle.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["line", "zone", "both"],
        help="Counting mode: line / zone / both",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Device for inference: 0 means first GPU, cpu means CPU",
    )
    parser.add_argument("--show", action="store_true", help="Show live tracking window")
    return parser.parse_args()


def color_by_id(track_id: int) -> tuple[int, int, int]:
    # Stable pseudo-random color for each ID.
    b = (37 * track_id) % 255
    g = (17 * track_id + 80) % 255
    r = (29 * track_id + 160) % 255
    return int(b), int(g), int(r)


def parse_pair(text: str) -> tuple[int, int]:
    x_str, y_str = text.split(",")
    return int(x_str.strip()), int(y_str.strip())


def parse_line(text: str) -> tuple[tuple[int, int], tuple[int, int]]:
    p1_str, p2_str = text.split(";")
    return parse_pair(p1_str), parse_pair(p2_str)


def parse_polygon(text: str) -> list[tuple[int, int]]:
    points = [parse_pair(item) for item in text.split(";")]
    if len(points) < 3:
        raise ValueError("Zone polygon needs at least 3 points")
    return points


def side_of_line(point: tuple[int, int], p1: tuple[int, int], p2: tuple[int, int]) -> float:
    x, y = point
    x1, y1 = p1
    x2, y2 = p2
    return (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)


def point_in_polygon(point: tuple[int, int], polygon: list[tuple[int, int]]) -> bool:
    contour = np.array(polygon, dtype=np.int32)
    return cv2.pointPolygonTest(contour, point, False) >= 0


def draw_tracking(
    frame,
    result,
    names: dict,
    track_age: dict[int, int],
    min_track_frames: int,
    track_history: dict[int, deque[tuple[int, int]]],
    line_p1: tuple[int, int],
    line_p2: tuple[int, int],
    line_margin: int,
    last_side_sign: dict[int, int],
    counted_ids: set[int],
    mode: str,
    zone_polygon: list[tuple[int, int]],
) -> tuple[any, int, int]:
    annotated = frame.copy()
    active_tracks = 0
    zone_ids_in_frame: set[int] = set()

    if result.boxes is None or len(result.boxes) == 0:
        return annotated, active_tracks, 0

    boxes = result.boxes.xyxy.int().cpu().tolist()
    confs = result.boxes.conf.cpu().tolist()
    classes = result.boxes.cls.int().cpu().tolist()
    ids = result.boxes.id.int().cpu().tolist() if result.boxes.id is not None else None

    for i, (box, conf, class_id) in enumerate(zip(boxes, confs, classes)):
        x1, y1, x2, y2 = box
        class_name = names.get(class_id, str(class_id))
        track_id = ids[i] if ids is not None else -1

        # Show only confirmed tracks with valid ID to reduce visual duplicates.
        if track_id < 0:
            continue

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        track_history[track_id].append((cx, cy))

        if mode in ("line", "both"):
            side_value = side_of_line((cx, cy), line_p1, line_p2)
            if side_value > line_margin:
                curr_sign = 1
            elif side_value < -line_margin:
                curr_sign = -1
            else:
                curr_sign = 0

            prev_sign = last_side_sign.get(track_id, 0)
            if prev_sign != 0 and curr_sign != 0 and prev_sign != curr_sign:
                if track_id not in counted_ids:
                    counted_ids.add(track_id)
            if curr_sign != 0:
                last_side_sign[track_id] = curr_sign

        if mode in ("zone", "both"):
            if point_in_polygon((cx, cy), zone_polygon):
                zone_ids_in_frame.add(track_id)

        age = track_age.get(track_id, 0)
        if age < min_track_frames:
            continue

        label = f"ID {track_id} | {class_name} {conf:.2f}"
        active_tracks += 1
        color = color_by_id(track_id)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
        points = list(track_history[track_id])
        for j in range(1, len(points)):
            cv2.line(annotated, points[j - 1], points[j], color, 2)

    return annotated, active_tracks, len(zone_ids_in_frame)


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

    frame_count = 0
    unique_ids = set()
    stable_unique_ids = set()
    track_age: dict[int, int] = {}
    track_history: dict[int, deque[tuple[int, int]]] = defaultdict(
        lambda: deque(maxlen=args.trail_len)
    )
    if args.classes.strip() == "-1":
        class_filter = None
    else:
        class_filter = [int(x.strip()) for x in args.classes.split(",") if x.strip()]
    if args.line.strip():
        line_p1, line_p2 = parse_line(args.line)
    else:
        line_p1, line_p2 = (width // 2, 0), (width // 2, height)
    if args.zone.strip():
        zone_polygon = parse_polygon(args.zone)
    else:
        zone_polygon = [
            (width // 4, height // 4),
            (width * 3 // 4, height // 4),
            (width * 3 // 4, height * 3 // 4),
            (width // 4, height * 3 // 4),
        ]
    last_side_sign: dict[int, int] = {}
    counted_ids: set[int] = set()
    last_zone_count = 0
    max_zone_count = 0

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
            classes=class_filter,
            device=args.device,
            verbose=False,
        )
        result = results[0]
        if result.boxes is not None and result.boxes.id is not None:
            current_ids = result.boxes.id.int().cpu().tolist()
            unique_ids.update(current_ids)
            for tid in current_ids:
                track_age[tid] = track_age.get(tid, 0) + 1
                if track_age[tid] >= args.min_track_frames:
                    stable_unique_ids.add(tid)
        else:
            current_ids = []

        annotated, active_tracks, zone_count = draw_tracking(
            frame,
            result,
            model.names,
            track_age,
            args.min_track_frames,
            track_history,
            line_p1,
            line_p2,
            args.line_margin,
            last_side_sign,
            counted_ids,
            args.mode,
            zone_polygon,
        )
        last_zone_count = zone_count
        max_zone_count = max(max_zone_count, zone_count)

        if args.mode in ("line", "both"):
            cv2.line(annotated, line_p1, line_p2, (0, 0, 255), 2)
        if args.mode in ("zone", "both"):
            zone_np = np.array(zone_polygon, dtype=np.int32)
            cv2.polylines(annotated, [zone_np], isClosed=True, color=(255, 0, 0), thickness=2)

        cv2.putText(
            annotated,
            (
                f"Frame: {frame_count + 1}  Active Tracks: {active_tracks}  "
                f"Stable IDs: {len(stable_unique_ids)}"
            ),
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )
        if args.mode in ("line", "both"):
            cv2.putText(
                annotated,
                f"Line Cross Count: {len(counted_ids)}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
        if args.mode in ("zone", "both"):
            zone_text_y = 90 if args.mode == "both" else 60
            cv2.putText(
                annotated,
                f"Zone Count: {zone_count}",
                (20, zone_text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
        writer.write(annotated)

        frame_count += 1
        if args.show:
            cv2.imshow("YOLOv8 + ByteTrack Tracking", annotated)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    print(f"Done. Processed {frame_count} frames.")
    print(f"Total unique IDs (raw): {len(unique_ids)}")
    print(f"Total unique IDs (stable, >= {args.min_track_frames} frames): {len(stable_unique_ids)}")
    if args.mode in ("line", "both"):
        print(f"Line cross count (unique IDs): {len(counted_ids)}")
    if args.mode in ("zone", "both"):
        print(f"Zone count (last frame): {last_zone_count}")
        print(f"Zone count (max): {max_zone_count}")
    print(f"Output saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
