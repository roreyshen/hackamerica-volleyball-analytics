"""
Run from the backend directory with the venv active:
  python benchmark.py

Tests MPS vs CPU inference speed and prints the exact chunk split to use.
"""
import time
import numpy as np
import torch
from ultralytics import YOLO

N_WARMUP = 5
N_FRAMES = 30
FRAME_H, FRAME_W = 720, 1280  # typical volleyball video resolution
P_CORES = 4                    # your M5 performance core count


def time_device(model_path, device, n_frames, num_threads=None):
    if num_threads:
        torch.set_num_threads(num_threads)

    model = YOLO(model_path)
    frames = [np.random.randint(0, 255, (FRAME_H, FRAME_W, 3), dtype=np.uint8)
              for _ in range(n_frames + N_WARMUP)]

    print(f"  Warming up {device}...", flush=True)
    for f in frames[:N_WARMUP]:
        model(f, device=device, verbose=False)

    print(f"  Timing {device} over {n_frames} frames...", flush=True)
    start = time.perf_counter()
    for f in frames[N_WARMUP:]:
        model(f, device=device, verbose=False)
    elapsed = time.perf_counter() - start

    fps = n_frames / elapsed
    ms_per_frame = elapsed / n_frames * 1000
    return fps, ms_per_frame


def print_split(k, label=""):
    print(f"\n  {'Chunk split' if not label else label} (k={k:.1f}):")
    for total in [128, 256, 384, 512, 768]:
        gpu_chunk = total / (2 + 1 / k)
        cpu_chunk = gpu_chunk / k
        print(f"    {total:>4} frames → "
              f"each GPU worker: {gpu_chunk:>5.0f} frames  "
              f"CPU worker: {cpu_chunk:>4.0f} frames  "
              f"({cpu_chunk/total*100:.0f}% to CPU)")


def main():
    print(f"\nBenchmark: yolov8s.pt  |  {N_FRAMES} frames at {FRAME_W}x{FRAME_H}\n")

    print("[ MPS (GPU) ]")
    mps_fps, mps_ms = time_device("yolov8s.pt", "mps", N_FRAMES)
    print(f"  → {mps_fps:.1f} fps  ({mps_ms:.1f} ms/frame)\n")

    print(f"[ CPU — {P_CORES} performance cores ]")
    cpu_fps, cpu_ms = time_device("yolov8s.pt", "cpu", N_FRAMES, num_threads=P_CORES)
    print(f"  → {cpu_fps:.1f} fps  ({cpu_ms:.1f} ms/frame)\n")

    k = mps_fps / cpu_fps

    print("=" * 55)
    print(f"  MPS:  {mps_fps:.1f} fps")
    print(f"  CPU:  {cpu_fps:.1f} fps")
    print(f"  k   : {k:.1f}x  (GPU is {k:.1f}x faster than CPU)")

    if k < 2:
        print("\n  CPU is close to GPU speed — splitting makes good sense.")
    elif k < 6:
        print("\n  Moderate gap — splitting still worthwhile, CPU handles ~10%.")
    else:
        print("\n  Large gap — CPU worker would be the bottleneck.")
        print("  Consider frame-skipping instead of a CPU split.")

    print_split(k)
    print()


if __name__ == "__main__":
    main()
