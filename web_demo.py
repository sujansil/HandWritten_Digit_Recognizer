"""Local web interface for the handwritten-digit model.

Requires the existing model_io.py, neural_network.py, draw_digit.py
and model_full_best.json in the same directory.
Run: python3 web_demo.py
"""
import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from draw_digit import SIZE, prepare_digit
from model_io import load_model
from neural_network import forward

ROOT = Path(__file__).resolve().parent
MAX_BODY = 128 * 1024


class DigitHandler(BaseHTTPRequestHandler):
    def send_bytes(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, payload):
        self.send_bytes(status, json.dumps(payload, allow_nan=False).encode("utf-8"),
                        "application/json; charset=utf-8")

    def do_GET(self):
        if self.path == "/":
            self.send_bytes(200, self.server.html, "text/html; charset=utf-8")
        elif self.path == "/favicon.ico":
            self.send_bytes(204, b"", "image/x-icon")
        else:
            self.send_json(404, {"error": "Not found."})

    def do_POST(self):
        if self.path != "/predict":
            self.send_json(404, {"error": "Not found."})
            return

        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Expected a JSON request."})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid request length."})
            return
        if not 0 < length <= MAX_BODY:
            self.send_json(413, {"error": "Invalid or oversized request."})
            return

        try:
            data = json.loads(self.rfile.read(length))
            pixels = data["pixels"]
            if not isinstance(pixels, list) or len(pixels) != SIZE * SIZE:
                raise ValueError("Expected a 112 × 112 image.")
            if any(type(p) is not int or not 0 <= p <= 255 for p in pixels):
                raise ValueError("Pixel values must be integers from 0 to 255.")
        except (ValueError, KeyError, TypeError):
            self.send_json(400, {"error": "Invalid image data."})
            return

        # The browser sends an 8-bit grayscale raster. Reuse the same
        # crop, resize, intensity centring and flattening as the Tk app.
        x = prepare_digit([p / 255 for p in pixels], SIZE)
        if x is None:
            self.send_json(400, {"error": "Draw a digit first."})
            return

        try:
            _, _, _, probs = forward(x, *self.server.parameters)
            if len(probs) != 10 or any(not math.isfinite(p) or p < 0 for p in probs):
                raise ValueError("Invalid model output")
            digit = probs.index(max(probs))
            self.send_json(200, {
                "prediction": digit,
                "probabilities": probs,
                "pixels": x,
            })
        except Exception as err:
            self.log_error("Inference failed: %s", err)
            self.send_json(500, {"error": "Inference failed. Check the server terminal."})


def main():
    parser = argparse.ArgumentParser(description="Run the local digit recognition web demo")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", type=Path, default=ROOT / "model_full_best.json")
    args = parser.parse_args()

    # Training is not part of this process: the checkpoint is loaded once.
    parameters = load_model(args.model)
    html = (ROOT / "web_demo.html").read_bytes()

    with ThreadingHTTPServer(("127.0.0.1", args.port), DigitHandler) as server:
        server.parameters = parameters
        server.html = html
        print(f"Model loaded: {args.model}", flush=True)
        print(f"Open http://127.0.0.1:{server.server_port} in your browser.", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
