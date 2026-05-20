import asyncio
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import cv2
from ultralytics import YOLO

from tracker import detect_ball

# job_id -> executor so we can cancel
_active_jobs: dict = {}

UPLOAD_DIR = Path("/tmp/volleyball")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

MAX_FILE_BYTES = 100 * 1024 * 1024  # 100 MB

app = FastAPI(title="Volleyball Analytics API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/analyze")
async def analyze_video(file: UploadFile = File(...), job_id: str = Query(default=None)):
    if file.content_type and file.content_type not in ("video/mp4", "video/quicktime", "application/octet-stream", "video/webm"):
        raise HTTPException(status_code=400, detail="Only mp4/mov files are accepted.")

    if not job_id:
        job_id = str(uuid.uuid4())
    input_path = UPLOAD_DIR / f"{job_id}_input.mp4"
    output_path = UPLOAD_DIR / f"{job_id}_output.mp4"

    # Stream upload to disk; enforce size limit without loading into memory.
    total = 0
    try:
        with open(input_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):  # 1 MB chunks
                total += len(chunk)
                if total > MAX_FILE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 100 MB limit.",
                    )
                f.write(chunk)
    except HTTPException:
        input_path.unlink(missing_ok=True)
        raise

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: detect_ball(str(input_path), str(output_path), job_id=job_id, active_jobs=_active_jobs),
        )
    except ValueError as exc:
        input_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        input_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        raise HTTPException(status_code=499, detail=str(exc))
    except Exception as exc:
        input_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}")
    finally:
        input_path.unlink(missing_ok=True)
        _active_jobs.pop(job_id, None)

    result["output_video"] = f"/video/{job_id}_output.mp4"
    return result


@app.post("/cancel/{job_id}")
def cancel_job(job_id: str):
    job = _active_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found or already finished.")
    job["pool"].terminate()
    _active_jobs.pop(job_id, None)
    return {"cancelled": True}


@app.get("/progress/{job_id}")
def get_progress(job_id: str):
    job = _active_jobs.get(job_id)
    if job is None:
        return {"processed": 0, "total": 0, "active": False}
    return {
        "processed": job["progress"].value,
        "total": job["total"],
        "active": True,
    }


@app.post("/debug-frame")
async def debug_frame(file: UploadFile = File(...)):
    """Run detection on first frame with no class filter — shows everything the model sees."""
    job_id = str(uuid.uuid4())
    input_path = UPLOAD_DIR / f"{job_id}_input.mp4"

    with open(input_path, "wb") as f:
        f.write(await file.read())

    try:
        cap = cv2.VideoCapture(str(input_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        model = YOLO("yolov8s.pt")

        sample_frames = [int(total * i / 10) for i in range(10)]
        ball_found = []

        for frame_idx in sample_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            results = model(frame, classes=[32], conf=0.1, verbose=False)
            for r in results:
                for box in r.boxes:
                    ball_found.append({
                        "frame": frame_idx,
                        "confidence": round(float(box.conf[0]), 3),
                    })

        cap.release()
        return {
            "total_frames": total,
            "frames_sampled": sample_frames,
            "ball_detections": ball_found,
            "verdict": "ball found in sampled frames" if ball_found else "no ball detected in any sampled frame — try a different video",
        }
    finally:
        input_path.unlink(missing_ok=True)


@app.get("/video/{filename}")
async def serve_video(filename: str, request: Request):
    # Reject anything that isn't a UUID-keyed output file we created.
    if (
        not filename.endswith("_output.mp4")
        or "/" in filename
        or ".." in filename
    ):
        raise HTTPException(status_code=404, detail="Not found.")

    path = UPLOAD_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video not found or expired.")

    file_size = path.stat().st_size
    range_header = request.headers.get("range")

    if range_header:
        try:
            spec = range_header.strip().replace("bytes=", "")
            start_s, end_s = spec.split("-", 1)
            start = int(start_s)
            end = int(end_s) if end_s else file_size - 1
        except (ValueError, AttributeError):
            raise HTTPException(status_code=416, detail="Invalid range.")

        if start >= file_size or end >= file_size or start > end:
            raise HTTPException(
                status_code=416,
                detail="Range Not Satisfiable",
                headers={"Content-Range": f"bytes */{file_size}"},
            )

        chunk_size = end - start + 1

        def _stream():
            with open(path, "rb") as f:
                f.seek(start)
                remaining = chunk_size
                while remaining > 0:
                    data = f.read(min(65536, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        return StreamingResponse(
            _stream(),
            status_code=206,
            media_type="video/mp4",
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(chunk_size),
            },
        )

    return FileResponse(path, media_type="video/mp4", headers={"Accept-Ranges": "bytes"})


# Serve frontend — must come after all API routes
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
