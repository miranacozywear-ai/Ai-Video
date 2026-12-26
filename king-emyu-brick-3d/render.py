import argparse
import concurrent.futures
import functools
import http.server
import os
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
CHROMIUM_PATH = "/opt/ms-playwright/chromium-1255/chrome-linux64/chrome"


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_server():
    handler = functools.partial(QuietHandler, directory=str(ROOT))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def launch_browser(p):
    launch_args = [
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--disable-dev-shm-usage",
        "--no-sandbox",
    ]
    kwargs = {"headless": True, "args": launch_args}
    if os.path.exists(CHROMIUM_PATH):
        kwargs["executable_path"] = CHROMIUM_PATH
    return p.chromium.launch(**kwargs)


def render_chunk(worker_id: int, url: str, frame_indices: list[int], fps: int, frames_dir: Path, scale: float):
    errors = []
    with sync_playwright() as p:
        browser = launch_browser(p)
        context = browser.new_context(
            viewport={"width": 540, "height": 960},
            device_scale_factor=scale,
        )
        page = context.new_page()
        page.on("pageerror", lambda e: errors.append(f"W{worker_id} PAGEERROR: {e}"))
        page.goto(url, wait_until="networkidle")
        page.wait_for_function("window.__READY__ === true", timeout=30000)

        for count, idx in enumerate(frame_indices, 1):
            t = idx / fps
            page.evaluate("t => window.setTime(t)", t)
            out_path = frames_dir / f"frame_{idx:05d}.jpg"
            page.screenshot(path=str(out_path), type="jpeg", quality=92)
            if count % 60 == 0 or count == len(frame_indices):
                print(f"[Worker {worker_id}] {count}/{len(frame_indices)} frames done", flush=True)

        browser.close()
    return errors


def run_full_parallel(output_mp4: Path, audio_src: Path, fps: int, duration: float, scale: float, workers: int, resume_dir: str | None = None):
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = Path(resume_dir) if resume_dir else Path(tempfile.mkdtemp(prefix="king_emyu_brick_"))
    frames_dir.mkdir(parents=True, exist_ok=True)
    httpd, port = start_server()
    url = f"http://127.0.0.1:{port}/index.html?manual=1"
    total_frames = int(round(fps * duration))
    t0 = time.time()

    missing = [
        idx for idx in range(total_frames)
        if not (frames_dir / f"frame_{idx:05d}.jpg").exists() or (frames_dir / f"frame_{idx:05d}.jpg").stat().st_size < 1024
    ]
    chunks = [missing[w::workers] for w in range(workers)]
    chunks = [c for c in chunks if c]
    all_errors = []

    try:
        print(f"Total {total_frames} frames ({duration:.2f}s @ {fps}fps). Remaining to render: {len(missing)} across {len(chunks)} workers...", flush=True)
        if chunks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as ex:
                futs = [
                    ex.submit(render_chunk, w + 1, url, chunks[w], fps, frames_dir, scale)
                    for w in range(len(chunks))
                ]
                for f in concurrent.futures.as_completed(futs):
                    all_errors.extend(f.result())

        if all_errors:
            print("BROWSER ERRORS:", all_errors, file=sys.stderr)
            sys.exit(1)

        render_dt = time.time() - t0
        print(f"All {total_frames} frames ready in {render_dt:.1f}s. Muxing MP4 + original audio...", flush=True)

        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", str(frames_dir / "frame_%05d.jpg"),
            "-i", str(audio_src),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-vf", "scale=1080:1920:flags=lanczos",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "19",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            "-shortest",
            str(output_mp4),
        ]
        res = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("FFMPEG ERROR:\n" + res.stderr[-1500:], file=sys.stderr)
            sys.exit(res.returncode)

        size_mb = output_mp4.stat().st_size / (1024 * 1024)
        print(f"SUCCESS: {output_mp4} ({size_mb:.2f} MB) total time {time.time() - t0:.1f}s", flush=True)
    finally:
        httpd.shutdown()
        if not resume_dir:
            shutil.rmtree(frames_dir, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "King_Emyu_Brick_Diorama_3D.mp4"))
    parser.add_argument("--audio", default=str(ROOT / "ref_king_emyu.mp4"))
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--duration", type=float, default=71.35)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume-dir", default=None)
    args = parser.parse_args()
    run_full_parallel(Path(args.out), Path(args.audio), args.fps, args.duration, args.scale, args.workers, args.resume_dir)
