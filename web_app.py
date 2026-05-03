import argparse
import json
import math
import mimetypes
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse, parse_qs


PROJECT_DIR = Path(__file__).resolve().parent
DOWNLOAD_DIR = PROJECT_DIR / "downloads"
FRONTEND_PATH = PROJECT_DIR / "frontend.html"

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
MAX_LOG_LINES = 500


def now() -> float:
    return time.time()


def update_job(job_id: str, **changes) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job:
            job.update(changes)


def append_log(job_id: str, line: str) -> None:
    line = str(line).rstrip()
    if not line:
        return

    stamped = time.strftime("%H:%M:%S")
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        logs = job.setdefault("logs", [])
        logs.append(f"[{stamped}] {line}")
        if len(logs) > MAX_LOG_LINES:
            del logs[: len(logs) - MAX_LOG_LINES]
        job["logText"] = "\n".join(logs)


def clean_number(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def update_progress(job_id: str, data: dict) -> None:
    downloaded = clean_number(data.get("downloaded_bytes")) or 0
    total = clean_number(data.get("total_bytes")) or clean_number(data.get("total_bytes_estimate"))
    percent = round((downloaded / total) * 100, 2) if total else None
    update_job(
        job_id,
        progress={
            "status": data.get("status"),
            "downloadedBytes": downloaded,
            "totalBytes": total,
            "percent": percent,
            "speed": clean_number(data.get("speed")),
            "eta": clean_number(data.get("eta")),
            "filename": data.get("filename"),
        },
    )


def read_text_if_exists(path: Path | None) -> str:
    if not path or not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        print(f"Could not read captions; continuing with video only: {exc}")
        return ""


def file_response_url(path: Path) -> str:
    relative = path.resolve().relative_to(DOWNLOAD_DIR.resolve())
    return "/files?path=" + quote(relative.as_posix())


def resolve_download_path(raw_path: str) -> Path:
    relative = Path(unquote(raw_path))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid file path")

    candidate = (DOWNLOAD_DIR / relative).resolve()
    try:
        candidate.relative_to(DOWNLOAD_DIR.resolve())
    except ValueError as exc:
        raise ValueError("Invalid file path") from exc

    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def run_download_job(job_id: str, payload: dict) -> None:
    try:
        from yt_movie_downloader import download_video_and_captions, transcribe_with_whisper

        def log(line: str) -> None:
            append_log(job_id, line)

        url = str(payload.get("url", "")).strip()
        caption_lang = str(payload.get("captionLang", "en") or "en").strip() or "en"
        whisper_fallback = bool(payload.get("whisperFallback", False))
        whisper_model = str(payload.get("whisperModel", "small") or "small").strip() or "small"
        whisper_language = str(payload.get("whisperLanguage", "") or "").strip() or None

        if not url:
            raise ValueError("Paste a YouTube URL first.")

        DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
        update_job(job_id, status="running", message="Downloading video in best available quality...")
        log("Starting job.")
        log(f"URL: {url}")
        log(f"Caption language: {caption_lang}")
        log(f"Whisper fallback: {'on' if whisper_fallback else 'off'}")

        video_path, video_id, caption_path = download_video_and_captions(
            url=url,
            output_dir=DOWNLOAD_DIR,
            lang=caption_lang,
            logger=log,
            progress_callback=lambda data: update_progress(job_id, data),
        )

        if not video_path.exists():
            raise FileNotFoundError(
                f"Video download did not produce a readable file. Video ID: {video_id}"
            )

        caption_warning = None
        if not caption_path and whisper_fallback:
            update_job(job_id, message="No YouTube captions found. Transcribing with Whisper...")
            log("No YouTube captions found. Starting Whisper fallback.")
            try:
                caption_path = transcribe_with_whisper(
                    video_path=video_path,
                    output_dir=DOWNLOAD_DIR,
                    model_size=whisper_model,
                    language=whisper_language,
                    logger=log,
                )
            except Exception as exc:
                caption_warning = str(exc)
                log(f"Whisper transcription failed; continuing with video only: {exc}")

        caption_text = read_text_if_exists(caption_path)
        if caption_path and not caption_text.strip():
            log("Caption file was empty or unreadable. Continuing with video only.")
            caption_path = None

        if caption_path:
            message = "Done."
        elif caption_warning:
            message = f"Done. Video downloaded, but captions/transcription failed: {caption_warning}"
        else:
            message = "Done. Video downloaded, but captions were not available."

        log(message)
        update_job(
            job_id,
            status="done",
            message=message,
            finishedAt=now(),
            video={
                "name": video_path.name,
                "url": file_response_url(video_path),
                "size": video_path.stat().st_size,
            },
            caption={
                "name": caption_path.name,
                "url": file_response_url(caption_path),
                "text": caption_text,
                "size": caption_path.stat().st_size,
            }
            if caption_path and caption_path.exists()
            else None,
        )
    except Exception as exc:
        append_log(job_id, f"ERROR: {exc}")
        for line in traceback.format_exc().rstrip().splitlines():
            append_log(job_id, line)
        update_job(
            job_id,
            status="error",
            message=str(exc),
            error=traceback.format_exc(),
            finishedAt=now(),
        )


class WebHandler(BaseHTTPRequestHandler):
    server_version = "YouTubeDownloadFrontend/1.0"

    def log_message(self, fmt: str, *args) -> None:
        print("[%s] %s" % (self.log_date_time_string(), fmt % args))

    def send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, text: str, status: int = 200) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)

        if parsed.path in {"/", "/index.html", "/frontend.html"}:
            self.serve_frontend()
            return

        if parsed.path.startswith("/api/jobs/"):
            job_id = parsed.path.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                payload = dict(job) if job else None
            if not payload:
                self.send_json({"error": "Job not found"}, status=404)
                return
            self.send_json(payload)
            return

        if parsed.path == "/files":
            params = parse_qs(parsed.query)
            raw_path = params.get("path", [""])[0]
            self.serve_download_file(raw_path)
            return

        self.send_text("Not found", status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/download":
            self.send_json({"error": "Not found"}, status=404)
            return

        try:
            payload = self.read_json_body()
            job_id = uuid.uuid4().hex
            job = {
                "id": job_id,
                "status": "queued",
                "message": "Queued.",
                "createdAt": now(),
                "finishedAt": None,
                "video": None,
                "caption": None,
                "progress": None,
                "logs": [],
                "logText": "",
            }
            with JOBS_LOCK:
                JOBS[job_id] = job

            worker = threading.Thread(
                target=run_download_job,
                args=(job_id, payload),
                daemon=True,
            )
            worker.start()
            self.send_json(job, status=202)
        except json.JSONDecodeError:
            self.send_json({"error": "Invalid JSON request body"}, status=400)
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=500)

    def serve_frontend(self) -> None:
        if not FRONTEND_PATH.exists():
            self.send_text("frontend.html was not found.", status=500)
            return
        body = FRONTEND_PATH.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def serve_download_file(self, raw_path: str) -> None:
        try:
            path = resolve_download_path(raw_path)
        except FileNotFoundError:
            self.send_text("File not found", status=404)
            return
        except ValueError as exc:
            self.send_text(str(exc), status=400)
            return

        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        file_size = path.stat().st_size
        start = 0
        end = file_size - 1
        status = 200

        range_header = self.headers.get("Range", "")
        if range_header.startswith("bytes="):
            range_value = range_header.removeprefix("bytes=").split(",", 1)[0].strip()
            if "-" in range_value:
                raw_start, raw_end = range_value.split("-", 1)
                if raw_start:
                    start = int(raw_start)
                if raw_end:
                    end = int(raw_end)
                start = max(0, min(start, file_size - 1))
                end = max(start, min(end, file_size - 1))
                status = 206

        content_length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(content_length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Content-Disposition", f"inline; filename*=UTF-8''{quote(path.name)}")
        self.end_headers()

        with path.open("rb") as file:
            file.seek(start)
            remaining = content_length
            while remaining > 0:
                chunk = file.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local HTML frontend for the YouTube downloader.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    args = parser.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), WebHandler)
    print(f"Open http://{args.host}:{args.port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
