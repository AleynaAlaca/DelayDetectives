"""Local web interface for the Phase 8 DelayDetectives prediction models."""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "webapp"
sys.path.insert(0, str(ROOT / "src"))
import predict  # noqa: E402

MODEL_FILES = predict.load_model_files(str(ROOT / "model"))


class Handler(BaseHTTPRequestHandler):
    def _headers(self, status=200, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_OPTIONS(self):
        self._headers(204)

    def do_GET(self):
        if self.path == "/api/health":
            self._headers(200)
            self.wfile.write(b'{"ok":true}')
            return
        if self.path in ("/", "/index.html"):
            content = (WEB / "index.html").read_bytes()
            self._headers(200, "text/html; charset=utf-8")
            self.wfile.write(content)
            return
        if self.path.startswith("/data/"):
            path = (WEB / self.path.lstrip("/")).resolve()
            if WEB.resolve() not in path.parents or not path.is_file():
                self._headers(404)
                self.wfile.write(b'{"error":"Not found"}')
                return
            content_type = "text/csv; charset=utf-8"
            self._headers(200, content_type)
            self.wfile.write(path.read_bytes())
            return
        self._headers(404)
        self.wfile.write(b'{"error":"Not found"}')

    def do_POST(self):
        if self.path != "/api/predict":
            self._headers(404)
            self.wfile.write(b'{"error":"Not found"}')
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size > 20_000:
                raise ValueError("Request is too large")
            payload = json.loads(self.rfile.read(size))
            required = ["airline", "origin", "destination", "date", "departure_time"]
            missing = [key for key in required if not payload.get(key)]
            if missing:
                raise ValueError("Missing required fields: " + ", ".join(missing))
            hhmm = int(str(payload["departure_time"]).replace(":", ""))
            result = predict.predict_flight(
                MODEL_FILES,
                payload["airline"], payload["origin"], payload["destination"],
                payload["date"], hhmm,
            )
            response = json.dumps(result).encode("utf-8")
            self._headers(200)
            self.wfile.write(response)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            response = json.dumps({"error": str(exc)}).encode("utf-8")
            self._headers(400)
            self.wfile.write(response)
        except Exception as exc:
            response = json.dumps({"error": "Prediction failed: " + str(exc)}).encode("utf-8")
            self._headers(500)
            self.wfile.write(response)

    def log_message(self, fmt, *args):
        print("[%s] %s" % (self.log_date_time_string(), fmt % args))


if __name__ == "__main__":
    port = 8000
    print(f"DelayDetectives is ready at http://localhost:{port}")
    print("Loaded the Phase 8 regression and classification models.")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
