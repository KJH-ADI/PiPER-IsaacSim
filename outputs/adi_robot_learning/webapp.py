"""Loopback-only viewer. No shell, arbitrary path, upload, model URL or device API."""

import json, mimetypes, re, shutil, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, unquote
from zipfile import BadZipFile
import dashboard_data
import domain_view
from records import ROOT
from goals import plan
from runner import state, launch, stop, folder_for


def video_range(header, size):
    if not header:
        return None
    match = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", header)
    if not match or not any(match.groups()) or size <= 0:
        raise ValueError("unsupported byte range")
    first, last = match.groups()
    start = int(first) if first else max(0, size - int(last))
    end = min(size - 1, int(last)) if last and first else size - 1
    if not 0 <= start <= end < size:
        raise ValueError("out of range")
    return start, end


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def headers_for(self, status, mime, size, content_range=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        if mime == "video/mp4":
            self.send_header("Accept-Ranges", "bytes")
            if content_range:
                self.send_header("Content-Range", content_range)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; form-action 'self'; object-src 'none'; base-uri 'none'",
        )
        self.end_headers()

    def reply(self, data, status=200):
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.headers_for(status, "application/json; charset=utf-8", len(raw))
        self.wfile.write(raw)

    def allowed(self):
        host = self.headers.get("Host", "")
        port = self.server.server_address[1]
        origin = self.headers.get("Origin")
        return host in (f"127.0.0.1:{port}", f"localhost:{port}") and origin in (
            None,
            "http://" + host,
        )

    def do_GET(self):
        if not self.allowed():
            return self.reply({"error": "local only"}, 403)
        path = unquote(urlsplit(self.path).path)
        if path == "/api/state":
            return self.reply(state())
        try:
            if match := re.fullmatch(r"/api/turn/([a-f0-9-]+)/([0-9]{1,3})", path):
                return self.reply(dashboard_data.yaw_pairs(match[1], int(match[2])))
            if path == "/api/domain":
                return self.reply(domain_view.overview())
            if match := re.fullmatch(r"/api/domain/conditions/(primary|stress)", path):
                return self.reply(domain_view.cohort(match[1]))
            if match := re.fullmatch(
                r"/api/domain/([a-f0-9-]+)/([0-9]{1,3})(?:/([0-9]{1,3}))?", path
            ):
                key, group, index = match.groups()
                return self.reply(
                    domain_view.trace(key, int(group), int(index))
                    if index is not None
                    else domain_view.cases(key, int(group))
                )
            if path == "/api/study":
                return self.reply(dashboard_data.overview())
            if match := re.fullmatch(
                r"/api/trace/([a-f0-9-]+)/([a-z_]+)/([0-9]{1,4})", path
            ):
                key, method, index = match.groups()
                return self.reply(dashboard_data.samples(key, method, int(index)))
            if match := re.fullmatch(r"/api/widths/([a-f0-9-]+)/([a-z_]+)", path):
                return self.reply(dashboard_data.widths(*match.groups()))
            if match := re.fullmatch(r"/api/validations/([a-f0-9-]+)", path):
                return self.reply(dashboard_data.validations(match.group(1)))
        except (OSError, ValueError, BadZipFile, KeyError, EOFError):
            return self.reply(
                {"error": "해당 실험의 저장된 기록을 확인할 수 없습니다."}, 404
            )
        if path in (
            "/",
            "/index.html",
            "/style.css",
            "/app.js",
            "/study.js",
            "/domain.js",
            "/domain.css",
            "/study.css",
        ):
            target = ROOT / "dashboard" / (path[1:] or "index.html")
        elif path in (
            "/gallery/placement.mp4",
            "/gallery/comparison.mp4",
            "/gallery/release.mp4",
            "/gallery/turn.mp4",
            "/gallery/domain.mp4",
            "/gallery/interlock.mp4",
        ):
            target = ROOT / "experiments" / path[1:]
        elif re.fullmatch(
            r"/research/placement_(?:metrics|contrasts|controls|positions|training|learning|gap|gap_angles|gap_changed|forces|matched|response|edges|contacts|exploration|budget|turn)\.csv",
            path,
        ):
            target = ROOT / path[1:]
        elif re.fullmatch(
            r"/research/level3_(?:frozen|examples|gap_protocol|edge_protocol|turn_protocol|protocol|release_example|response|reproduction)\.md",
            path,
        ):
            target = ROOT / path[1:]
        elif re.fullmatch(
            r"/research/(?:level4_(?:pilot|frozen|reproduction|camera|bias|transfer|optics|exchange)\.md|domain_(?:replay|disagreements|optics(?:_cases)?|exchange(?:_contrasts|_seeds|_budget|_cases|_scenes|_stages)?|transfer(?:_contrasts|_seeds|_budget|_cases|_learning|_scenes)?|contacts|exceptions|bias|bias_cases|methods|seeds|factors|guards|scenes|sweep|colors|budget|learning|contrasts|vision|outcomes)\.csv)",
            path,
        ):
            target = ROOT / path[1:]
        elif re.fullmatch(r"/docs/[\w-]+\.(?:md|png)", path):
            target = ROOT / path[1:]
        elif match := re.fullmatch(
            r"/files/([a-f0-9-]+)/([a-zA-Z0-9_-]+\.(?:mp4|csv|json|jsonl|png|pt|log|txt|npy|npz|usda))",
            path,
        ):
            try:
                target = folder_for(match[1]) / match[2]
            except ValueError:
                return self.reply({"error": "invalid id"}, 400)
        else:
            return self.reply({"error": "unknown path"}, 404)
        if (
            not target.is_file()
            or target.is_symlink()
            or not target.resolve().is_relative_to(ROOT)
        ):
            return self.reply({"error": "missing file"}, 404)
        mime = mimetypes.guess_type(target)[0] or "application/octet-stream"
        if target.suffix in (".md", ".log", ".txt", ".jsonl"):
            mime = "text/plain; charset=utf-8"
        with target.open("rb") as file:
            import os

            length = os.fstat(file.fileno()).st_size
            requested = self.headers.get("Range") if mime == "video/mp4" else None
            try:
                bounds = video_range(requested, length)
            except ValueError:
                self.headers_for(416, mime, 0, f"bytes */{length}")
                return
            try:
                if bounds:
                    start, end = bounds
                    remaining = end - start + 1
                    self.headers_for(
                        206, mime, remaining, f"bytes {start}-{end}/{length}"
                    )
                    file.seek(start)
                    while remaining:
                        data = file.read(min(remaining, 1024 * 128))
                        if not data:
                            break
                        self.wfile.write(data)
                        remaining -= len(data)
                else:
                    self.headers_for(200, mime, length)
                    shutil.copyfileobj(file, self.wfile)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_POST(self):
        if not self.allowed() or self.headers.get_content_type() != "application/json":
            return self.reply({"error": "localhost JSON 요청만 허용합니다."}, 403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 8192:
                raise ValueError("입력 크기가 올바르지 않습니다.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("JSON 객체가 필요합니다.")
            if self.path == "/api/plan":
                return self.reply(plan(data.get("goal")))
            if self.path == "/api/domain/run":
                from domain.launch import launch as launch_domain

                key, job = launch_domain(data)
                threading.Thread(target=job.wait, daemon=True).start()
                return self.reply(dict(id=key), 202)
            if self.path == "/api/domain/movie":
                from perception.runner import replay_request, launch as launch_movie

                if set(data) != {"id", "group", "index"}:
                    raise ValueError("재생할 실험, 제어군, 장면 번호가 필요합니다.")
                key, job = launch_movie(
                    replay_request(data["id"], data["group"], data["index"])
                )
                threading.Thread(target=job.wait, daemon=True).start()
                return self.reply(dict(id=key), 202)
            if self.path == "/api/run":
                key, job = launch(data)
                threading.Thread(target=job.wait, daemon=True).start()
                return self.reply(dict(id=key), 202)
            if self.path == "/api/stop":
                stop(data.get("id"))
                return self.reply(dict(id=data["id"]))
            return self.reply({"error": "unknown path"}, 404)
        except (ValueError, TypeError, OverflowError, OSError, RecursionError) as exc:
            return self.reply({"error": str(exc)[:400]}, 400)


def serve(port=8740):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(
            f"ADI Lab · http://127.0.0.1:{server.server_address[1]}  |  종료 Ctrl+C",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
