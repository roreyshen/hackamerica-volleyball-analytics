import cv2
import math
import numpy as np
import multiprocessing as mp
from pathlib import Path
import torch
from ultralytics import YOLO

BALL_CLASS_ID = 32
PERSON_CLASS_ID = 0
MAX_DURATION_SECONDS = 120
BALL_PROXIMITY_FRACTION = 0.05

WHITE_LOWER = np.array([0, 0, 180])
WHITE_UPPER = np.array([180, 60, 255])
BALL_MIN_RADIUS_FRAC = 0.005
BALL_MAX_RADIUS_FRAC = 0.04

IOU_THRESHOLD = 0.3
MAX_MISSED_FRAMES = 15
PERSON_CONF = 0.4

HIT_ACCEL_THRESHOLD    = 15.0  # px/frame² — magnitude of velocity change at contact
HIT_COOLDOWN_SECONDS   = 0.3   # minimum gap between registered hits
HIT_SMOOTH_WINDOW      = 5     # frames averaged before velocity calc
DIG_INCOMING_DOWN_DEG  = 20    # ball must be falling ≥ this many degrees below horizontal
DIG_OUTGOING_UP_DEG    = 20    # ball must leave ≥ this many degrees above horizontal
MIN_RALLY_FRAMES = 10

K_RATIO   = 4.0  # conservative GPU/CPU speed ratio (measured 3.3x, padded to 4x so GPU never waits)
CPU_CORES = 4    # P-cores to give the CPU worker

PLAYER_COLORS = [
    (255, 50, 50), (50, 255, 50), (50, 50, 255), (255, 255, 50),
    (255, 50, 255), (50, 255, 255), (200, 100, 50), (100, 50, 200),
    (50, 200, 100), (200, 50, 100), (150, 200, 50), (50, 150, 200),
    (200, 150, 50), (50, 200, 150), (150, 50, 200), (200, 200, 100),
    (100, 200, 200), (200, 100, 200), (128, 128, 50), (50, 128, 128),
]


def _get_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Player tracker
# ---------------------------------------------------------------------------

def _iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


class PlayerTracker:
    def __init__(self):
        self._next_id = 1
        self._tracks = {}

    def update(self, detections):
        unmatched_dets = list(range(len(detections)))
        matched_ids = set()

        for tid, track in list(self._tracks.items()):
            best_iou = IOU_THRESHOLD
            best_det = None
            for di in unmatched_dets:
                score = _iou(track["box"], detections[di])
                if score > best_iou:
                    best_iou = score
                    best_det = di
            if best_det is not None:
                self._tracks[tid]["box"] = detections[best_det]
                self._tracks[tid]["missed"] = 0
                matched_ids.add(tid)
                unmatched_dets.remove(best_det)
            else:
                self._tracks[tid]["missed"] += 1

        self._tracks = {
            tid: t for tid, t in self._tracks.items()
            if t["missed"] <= MAX_MISSED_FRAMES
        }

        for di in unmatched_dets:
            self._tracks[self._next_id] = {"box": detections[di], "missed": 0}
            self._next_id += 1

        result = []
        for tid, track in self._tracks.items():
            x1, y1, x2, y2 = track["box"]
            result.append({
                "id": tid,
                "box": [x1, y1, x2, y2],
                "cx": int((x1 + x2) / 2),
                "cy": int((y1 + y2) / 2),
            })
        return result


# ---------------------------------------------------------------------------
# Ball detection helpers
# ---------------------------------------------------------------------------

def _color_detect_ball(frame, motion_mask, frame_w, frame_h):
    min_r = max(3, int(frame_w * BALL_MIN_RADIUS_FRAC))
    max_r = max(min_r + 2, int(frame_w * BALL_MAX_RADIUS_FRAC))

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, WHITE_LOWER, WHITE_UPPER)
    combined = cv2.bitwise_and(white_mask, motion_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    combined = cv2.dilate(combined, kernel, iterations=1)

    blurred = cv2.GaussianBlur(combined, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=frame_w * 0.03, param1=50, param2=12,
        minRadius=min_r, maxRadius=max_r,
    )
    if circles is None:
        return None

    best = None
    best_fill = -1
    for circle in circles[0]:
        cx, cy, r = int(circle[0]), int(circle[1]), int(circle[2])
        mask = np.zeros(combined.shape, dtype=np.uint8)
        cv2.circle(mask, (cx, cy), r, 255, -1)
        fill = cv2.countNonZero(cv2.bitwise_and(combined, mask))
        if fill > best_fill:
            best_fill = fill
            best = {"x": cx, "y": cy, "confidence": 0.3, "method": "color"}
    return best


# ---------------------------------------------------------------------------
# Parallel chunk processor (must be top-level for multiprocessing pickling)
# ---------------------------------------------------------------------------

def _process_chunk(args):
    video_path, start_frame, end_frame, total_frames, temp_output_path, device, progress, chunk_id = args

    if device == "cpu":
        torch.set_num_threads(CPU_CORES)
    model = YOLO("yolov8s.pt")
    print(f"[chunk {start_frame}-{end_frame}] device={device}", flush=True)
    tracker = PlayerTracker()

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))

    ball_positions = []
    player_tracks_by_frame = []
    progress_batch = 0
    prev_frame = None

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    for frame_idx in range(start_frame, end_frame):
        ret, frame = cap.read()
        if not ret:
            break

        # Single YOLO inference for both ball and players — same cost as one class.
        # Use the lower ball threshold so YOLO returns all candidates; filter
        # persons to PERSON_CONF afterwards.
        results = model(
            frame, classes=[BALL_CLASS_ID, PERSON_CLASS_ID],
            conf=0.15, verbose=False, device=device, imgsz=416,
        )
        best = None
        person_boxes = []
        for r in results:
            for box in r.boxes:
                cls  = int(box.cls[0])
                conf = float(box.conf[0])
                if cls == BALL_CLASS_ID:
                    if best is None or conf > best["confidence"]:
                        bx1, by1, bx2, by2 = box.xyxy[0].cpu().tolist()
                        best = {
                            "x": int((bx1 + bx2) / 2),
                            "y": int((by1 + by2) / 2),
                            "confidence": round(conf, 3),
                            "method": "yolo",
                        }
                elif cls == PERSON_CLASS_ID and conf >= PERSON_CONF:
                    bx1, by1, bx2, by2 = [int(v) for v in box.xyxy[0].cpu().tolist()]
                    person_boxes.append([bx1, by1, bx2, by2])

        if best is None and prev_frame is not None:
            diff = cv2.absdiff(frame, prev_frame)
            gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            _, motion_mask = cv2.threshold(gray_diff, 25, 255, cv2.THRESH_BINARY)
            best = _color_detect_ball(frame, motion_mask, width, height)

        prev_frame = frame.copy()

        if best:
            ball_positions.append({"frame": frame_idx, "chunk": chunk_id, **best})
            print(f"frame {frame_idx:>5}/{total_frames}  ball ({best['x']:>4}, {best['y']:>4})  conf={best['confidence']:.2f}", flush=True)
            color = (0, 200, 255) if best.get("method") == "color" else (0, 255, 0)
            cv2.circle(frame, (best["x"], best["y"]), 18, color, 2)
            label = "color" if best.get("method") == "color" else f"{best['confidence']:.2f}"
            cv2.putText(frame, label, (best["x"] + 20, best["y"] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        players = tracker.update(person_boxes)
        player_tracks_by_frame.append({"frame": frame_idx, "players": [
            {"id": p["id"], "cx": p["cx"], "cy": p["cy"]} for p in players
        ]})

        for p in players:
            pid = p["id"]
            color = PLAYER_COLORS[(pid - 1) % len(PLAYER_COLORS)]
            x1, y1, x2, y2 = p["box"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"P{pid}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        writer.write(frame)

        progress_batch += 1
        if progress is not None and progress_batch >= 5:
            progress.value += progress_batch
            progress_batch = 0

    if progress is not None and progress_batch > 0:
        progress.value += progress_batch

    cap.release()
    writer.release()

    return ball_positions, player_tracks_by_frame


# ---------------------------------------------------------------------------
# Event detection
# ---------------------------------------------------------------------------

def _smooth_positions(ball_positions):
    """Rolling average over HIT_SMOOTH_WINDOW frames to suppress jitter.
    Never averages across chunk boundaries to avoid phantom velocity readings
    at seams between parallel workers."""
    n = len(ball_positions)
    smoothed = []
    half = HIT_SMOOTH_WINDOW // 2
    for i, pos in enumerate(ball_positions):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        # Keep only positions from the same chunk as the centre position.
        window = [p for p in ball_positions[lo:hi] if p.get("chunk") == pos.get("chunk")]
        smoothed.append({
            "frame": pos["frame"],
            "x": sum(p["x"] for p in window) / len(window),
            "y": sum(p["y"] for p in window) / len(window),
        })
    return smoothed


def _detect_events(ball_positions, fps):
    if len(ball_positions) < 3:
        return {"hits": [], "rallies": [], "total_hits": 0}

    smoothed = _smooth_positions(ball_positions)
    cooldown_frames = int(fps * HIT_COOLDOWN_SECONDS)
    last_hit_frame = -cooldown_frames - 1

    hits = []
    digs = []
    for i in range(1, len(smoothed) - 1):
        prev = smoothed[i - 1]
        cur  = smoothed[i]
        nxt  = smoothed[i + 1]

        if cur["frame"] - prev["frame"] > 5 or nxt["frame"] - cur["frame"] > 5:
            continue

        dx1 = cur["x"] - prev["x"]
        dy1 = cur["y"] - prev["y"]
        dx2 = nxt["x"] - cur["x"]
        dy2 = nxt["y"] - cur["y"]

        # Acceleration: magnitude of the velocity-change vector.
        # Catches reversals, speed spikes, and off-axis redirections that
        # a pure dot-product check (which requires >90° turn) misses.
        accel = ((dx2 - dx1) ** 2 + (dy2 - dy1) ** 2) ** 0.5

        in_cooldown = (cur["frame"] - last_hit_frame) < cooldown_frames
        if accel > HIT_ACCEL_THRESHOLD and not in_cooldown:
            orig = ball_positions[i]
            event = {
                "frame": orig["frame"],
                "time_seconds": round(orig["frame"] / fps, 2),
                "x": orig["x"],
                "y": orig["y"],
            }
            # Dig: ball falling at >= DIG_INCOMING_DOWN_DEG below horizontal,
            # redirected upward at >= DIG_OUTGOING_UP_DEG above horizontal.
            # Normalise both vectors so the check is angle-only, not speed-dependent.
            speed_in  = (dx1 ** 2 + dy1 ** 2) ** 0.5
            speed_out = (dx2 ** 2 + dy2 ** 2) ** 0.5
            down_thresh = math.sin(math.radians(DIG_INCOMING_DOWN_DEG))
            up_thresh   = math.sin(math.radians(DIG_OUTGOING_UP_DEG))
            # In image coords y increases downward, so dy > 0 means falling.
            if (speed_in  > 1 and dy1 / speed_in  >  down_thresh and
                    speed_out > 1 and dy2 / speed_out < -up_thresh):
                digs.append(event)
            else:
                hits.append(event)
            last_hit_frame = cur["frame"]

    rallies = []
    if ball_positions:
        start = ball_positions[0]["frame"]
        prev_frame = ball_positions[0]["frame"]
        for pos in ball_positions[1:]:
            gap = pos["frame"] - prev_frame
            if gap > 30:
                length = prev_frame - start
                if length >= MIN_RALLY_FRAMES:
                    rallies.append({
                        "start_frame": start,
                        "end_frame": prev_frame,
                        "start_time": round(start / fps, 2),
                        "end_time": round(prev_frame / fps, 2),
                        "duration_seconds": round((prev_frame - start) / fps, 2),
                    })
                start = pos["frame"]
            prev_frame = pos["frame"]
        length = prev_frame - start
        if length >= MIN_RALLY_FRAMES:
            rallies.append({
                "start_frame": start,
                "end_frame": prev_frame,
                "start_time": round(start / fps, 2),
                "end_time": round(prev_frame / fps, 2),
                "duration_seconds": round((prev_frame - start) / fps, 2),
            })

    # Serve: first hit/dig within 20 frames of each rally start
    serves = []
    remaining_hits = []
    remaining_digs = []
    rally_start_frames = [r["start_frame"] for r in rallies]

    for event in hits:
        is_serve = any(0 <= event["frame"] - s <= 20 for s in rally_start_frames)
        if is_serve:
            serves.append(event)
        else:
            remaining_hits.append(event)

    for event in digs:
        is_serve = any(0 <= event["frame"] - s <= 20 for s in rally_start_frames)
        if is_serve:
            serves.append(event)
        else:
            remaining_digs.append(event)

    return {
        "hits": remaining_hits,
        "digs": remaining_digs,
        "serves": serves,
        "rallies": rallies,
        "total_hits": len(remaining_hits),
        "total_digs": len(remaining_digs),
        "total_serves": len(serves),
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def detect_ball(video_path, output_path, job_id=None, active_jobs=None):
    cap = cv2.VideoCapture(video_path)
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    duration = total_frames / fps
    if duration > MAX_DURATION_SECONDS:
        raise ValueError(
            f"Video is {duration:.1f}s — limit is {MAX_DURATION_SECONDS}s. "
            "Trim the clip and re-upload."
        )

    tmp_dir = Path("/tmp/volleyball")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Unequal split: 2 MPS workers + 1 CPU worker sized so all finish together.
    # gpu_chunk = total / (2 + 1/K_RATIO), cpu_chunk = remainder
    gpu_chunk = int(total_frames / (2 + 1 / K_RATIO))
    cpu_chunk = total_frames - 2 * gpu_chunk

    manager = mp.Manager()
    progress = manager.Value("i", 0)

    chunks = [
        (video_path, 0,             gpu_chunk,       total_frames, str(tmp_dir / "chunk_0.mp4"), "mps", progress, 0),
        (video_path, gpu_chunk,     2 * gpu_chunk,   total_frames, str(tmp_dir / "chunk_1.mp4"), "mps", progress, 1),
        (video_path, 2 * gpu_chunk, total_frames,    total_frames, str(tmp_dir / "chunk_2.mp4"), "cpu", progress, 2),
    ]

    import time
    t_start = time.perf_counter()
    print(
        f"Processing {total_frames} frames: "
        f"2x MPS ({gpu_chunk} frames each) + 1x CPU ({cpu_chunk} frames)",
        flush=True,
    )

    pool = mp.Pool(processes=len(chunks))
    if job_id is not None and active_jobs is not None:
        active_jobs[job_id] = {"pool": pool, "progress": progress, "total": total_frames}

    try:
        results = pool.map(_process_chunk, chunks)
        pool.close()
        pool.join()
    except Exception as e:
        import traceback
        print("[detect_ball] pool.map failed:", repr(e), flush=True)
        traceback.print_exc()
        pool.terminate()
        pool.join()
        manager.shutdown()
        raise RuntimeError(f"Job was cancelled: {e}")

    elapsed = time.perf_counter() - t_start
    print(f"Processing done in {elapsed:.1f}s ({total_frames/elapsed:.1f} fps throughput)", flush=True)

    manager.shutdown()

    # Merge data and stitch video in chunk order
    all_ball_positions = []
    all_player_tracks  = []
    for ball_pos, player_tracks in results:
        all_ball_positions.extend(ball_pos)
        all_player_tracks.extend(player_tracks)

    all_ball_positions.sort(key=lambda p: p["frame"])
    all_player_tracks.sort(key=lambda p: p["frame"])

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    for _, _, _, _, temp_path, _, _, _ in chunks:
        tmp_cap = cv2.VideoCapture(temp_path)
        while True:
            ret, frame = tmp_cap.read()
            if not ret:
                break
            writer.write(frame)
        tmp_cap.release()
        Path(temp_path).unlink(missing_ok=True)
    writer.release()

    # Mux the original audio track back in, then move the moov atom to the start
    # so browsers can start playback without downloading the whole file.
    # Requires ffmpeg (brew install ffmpeg). Skipped silently if not installed.
    import subprocess, shutil
    if shutil.which("ffmpeg"):
        tmp_fixed = output_path + ".fix.mp4"
        result = subprocess.run(
            [
                "ffmpeg",
                "-i", output_path,   # annotated (video only)
                "-i", video_path,    # original (audio source)
                "-map", "0:v:0",
                "-map", "1:a:0?",    # ? = optional — works for silent clips
                "-c:v", "copy",
                "-c:a", "aac",
                "-shortest",
                "-movflags", "+faststart",
                "-y", tmp_fixed,
            ],
            capture_output=True,
        )
        if result.returncode == 0:
            Path(tmp_fixed).replace(output_path)
        else:
            Path(tmp_fixed).unlink(missing_ok=True)

    frame_count    = total_frames
    detection_rate = (len(all_ball_positions) / frame_count * 100) if frame_count > 0 else 0.0
    events         = _detect_events(all_ball_positions, fps)

    return {
        "frame_count": frame_count,
        "fps": round(fps, 2),
        "duration_seconds": round(frame_count / fps, 2),
        "ball_positions": all_ball_positions,
        "ball_detection_rate": round(detection_rate, 1),
        "player_tracks": all_player_tracks,
        "events": events,
    }
