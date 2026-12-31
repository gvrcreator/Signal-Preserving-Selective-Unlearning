from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from unlearn_engine import run_unlearning_pipeline


class APIHandler(BaseHTTPRequestHandler):

  def _send_json(self, code, payload):
    self.send_response(code)
    self.send_header("Content-Type", "application/json")
    self.send_header("Access-Control-Allow-Origin", "*")
    self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
    self.send_header("Access-Control-Allow-Headers", "Content-Type")
    self.end_headers()
    self.wfile.write(json.dumps(payload).encode("utf-8"))

  def do_OPTIONS(self):
    self._send_json(200, {"status": "ok"})

  def do_POST(self):
    if self.path != "/analyze":
      self._send_json(404, {"status": "error", "message": "Use POST /analyze"})
      return

    length = int(self.headers.get("Content-Length", 0))
    data = json.loads(self.rfile.read(length).decode("utf-8"))

    result = run_unlearning_pipeline(
        csv_text=data.get("csv_text", ""),
        label_col=data.get("label_col", "Class"),
        rule_col=data.get("rule_col", "Amount"),
        rule_val=float(data.get("rule_val", 200.0)),
        tau=float(data.get("tau", 3.0)),
        sigma=float(data.get("sigma", 0.05)),
    )
    self._send_json(200, result)


if __name__ == "__main__":
  print("JSON API Server live at: http://localhost:8000/analyze")
  HTTPServer(("0.0.0.0", 8000), APIHandler).serve_forever()
