"""Local web interface for the Phase 8 DelayDetectives prediction models."""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"

# Pages: "/" is the website in web/, "/webapp/" is the first (Turkish) interface in webapp/.
PAGES = {
    "/": (ROOT / "web" / "index.html", "text/html; charset=utf-8"),
    "/index.html": (ROOT / "web" / "index.html", "text/html; charset=utf-8"),
    "/app.js": (ROOT / "web" / "app.js", "text/javascript; charset=utf-8"),
    "/styles.css": (ROOT / "web" / "styles.css", "text/css; charset=utf-8"),
    "/webapp/": (ROOT / "webapp" / "index.html", "text/html; charset=utf-8"),
}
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
        if self.path in PAGES:
            file, content_type = PAGES[self.path]
            self._headers(200, content_type)
            self.wfile.write(file.read_bytes())
            return
        if self.path.startswith("/data/"):
            # The lists for the form are the CSV tables of Phase 8 in model/
            path = MODEL / self.path[len("/data/"):]
            if path.parent != MODEL or path.suffix != ".csv" or not path.is_file():
                self._headers(404)
                self.wfile.write(b'{"error":"Not found"}')
                return
            self._headers(200, "text/csv; charset=utf-8")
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
            # 0 is a valid departure time (00:00), so only empty values count as missing
            missing = [key for key in required if payload.get(key) in (None, "")]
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
    # Another port can be given when 8000 is busy: python app.py 8080
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"DelayDetectives is ready at http://localhost:{port}")
    print("Loaded the Phase 8 regression and classification models.")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
