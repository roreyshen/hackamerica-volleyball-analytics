# Volleyball Analytics

Upload a short volleyball clip, get back an annotated video plus ball tracks, player tracks, and detected events (hits, digs, serves, rallies).

## Stack

- **Backend:** FastAPI + Uvicorn
- **Detection:** YOLOv8s (ball = COCO class 32, person = class 0) via Ultralytics
- **Video I/O:** OpenCV, ffmpeg (for audio mux + faststart)
- **Parallelism:** 3-worker `multiprocessing.Pool` — 2 on Apple Silicon MPS, 1 on CPU
- **Frontend:** single static `index.html` served by FastAPI (Tailwind via CDN)

## Requirements

- macOS with Apple Silicon (MPS acceleration). CPU-only works, just slower.
- Python 3.9+
- ffmpeg on `$PATH` — optional, enables muxing the original audio and moving the moov atom to the front so the browser can start playback before the file finishes downloading. `brew install ffmpeg`.

## Running

```
cd ~/volleyball-analytics
./start.sh
```

First run creates a venv and installs dependencies. Then open <http://localhost:8000>. Upload an `.mp4` or `.mov` (up to 100 MB, 120 s). The processing log prints to the terminal as `frame N/TOTAL ball (x, y) conf=...`.

## Stopping the server

Focus the terminal running `./start.sh` and press `Ctrl+C`. Closing the terminal window also kills it. Uvicorn is running in the foreground, so there's nothing left over — but the three multiprocessing workers occasionally print a `resource_tracker: leaked semaphore` warning on shutdown. It's harmless.

If you closed the terminal without Ctrl+C and the port stays busy, find and kill the leftover process:

```
lsof -ti :8000 | xargs kill -9
```

## Restarting after a code change

Uvicorn is launched with `--reload` (`start.sh`), so edits to `.py` files auto-reload. Frontend edits (`index.html`) just need a browser refresh. Changes to `start.sh` or `requirements.txt` require a full restart.

## Troubleshooting

- **`./start.sh: no such file or directory`** — you're in the wrong folder. `cd ~/volleyball-analytics` first.
- **Browser can't reach `localhost:8000`** — the server isn't running, or it crashed. Check the terminal.
- **"Address already in use"** on startup — an old server is still bound to 8000. Use the `lsof` command above.
- **`ffmpeg not found` warning** — audio won't be muxed into the output and the video may take longer to start playing in the browser. `brew install ffmpeg` to fix.
- **Slow processing / no MPS** — first run downloads YOLO weights (~22 MB). If `_get_device()` returns `cpu` on Apple Silicon, your PyTorch build doesn't have MPS; reinstall with `pip install --upgrade torch`.
- **Leftover temp files** — inputs/outputs live in `/tmp/volleyball/`. Clear with `rm -rf /tmp/volleyball` (safe; the server recreates it).

## Limits

- **120 s** max clip duration (`MAX_DURATION_SECONDS` in `backend/tracker.py`)
- **100 MB** max upload (`MAX_FILE_BYTES` in `backend/main.py`)

## API

- `POST /analyze?job_id=<uuid>` — multipart upload, returns ball/player tracks + event summary + output video URL
- `GET  /progress/{job_id}` — frames processed so far
- `POST /cancel/{job_id}` — terminates the worker pool for a job
- `GET  /video/{filename}` — serves the annotated output
- `POST /debug-frame` — samples 10 frames with no class filter; useful for checking whether YOLO sees the ball at all in a given clip

## How the pipeline works

1. Video is split into 3 chunks. Each MPS chunk gets `frames / (2 + 1/K_RATIO)` frames; the CPU worker gets the remainder. `K_RATIO = 4.0` is a conservative GPU/CPU speed ratio so all three workers finish around the same time.
2. Each worker runs a MOG2 background subtractor, finds motion ROIs, and runs YOLO on the 320×320 crops (cheaper than full-frame inference). Falls back to full-frame YOLO, then to an HSV+Hough color detector.
3. A small IoU tracker assigns persistent IDs to players.
4. After the chunks finish, ball positions are smoothed (5-frame window) and events are detected:
   - **Hit:** velocity direction flip above `HIT_VELOCITY_THRESHOLD` with a cooldown
   - **Dig:** falling ball (`dy > 0`) redirected upward
   - **Rally:** consecutive detections with < 30-frame gaps, min 10 frames long
   - **Serve:** first hit/dig within 20 frames of a rally start
5. Chunks are stitched, then ffmpeg remuxes audio and adds `+faststart`.

## Project layout

```
backend/
  main.py         FastAPI app, upload/analyze/cancel/progress endpoints
  tracker.py      detection, tracking, event logic, parallel pipeline
  requirements.txt
frontend/
  index.html      upload UI + results view
start.sh          venv bootstrap + uvicorn launch
```

## Monitoring while it runs

Split your terminal and run one of these alongside `./start.sh`:

- Activity Monitor → Window → GPU History (Cmd+4)
- `sudo asitop` — CPU (P/E cores), GPU, ANE, and power in a live TUI
- `top -o cpu` — CPU only, built in
