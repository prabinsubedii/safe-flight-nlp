import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from safe_flight.classroom import checker_example, classroom_maps, load_checker_examples, run_classroom_mission
from safe_flight.learned_fields import MODEL_PATH, understand_fields
from safe_flight.learning import understand_learned
from safe_flight.rules import understand
from safe_flight.train import scenario_context
from safe_flight.world import PrototypeLimitError, validate_scenario


ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).with_name("static")


def load_scenarios():
    scenarios = {}
    for filename in ("format_examples.json", "synthetic_missions.json"):
        document = json.loads((ROOT / "data" / filename).read_text(encoding="utf-8"))
        if document["schema_version"] != 1:
            raise ValueError("Only scenario schema version 1 is supported.")
        examples = document["scenarios"]
        if filename == "synthetic_missions.json":
            examples = [example for example in examples if example["split"] == "train"][:3]
        for example in examples:
            scenario = scenario_context(example)
            validate_scenario(scenario)
            scenarios[example["scenario_id"]] = scenario
    return scenarios


class DemoServer(ThreadingHTTPServer):
    def __init__(self, port):
        self.scenarios = load_scenarios()
        self.scenarios.update(classroom_maps())
        for scenario in self.scenarios.values():
            validate_scenario(scenario)
        self.checker_catalog = load_checker_examples()
        self.model = load_model(Path("artifacts/learned_model.json"), 1)
        self.field_model = load_model(MODEL_PATH, 2)
        super().__init__(("127.0.0.1", port), DemoHandler)


def load_model(path, version):
    path = ROOT / path
    if not path.exists():
        return None
    model = json.loads(path.read_text(encoding="utf-8"))
    if model["model_version"] != version:
        raise ValueError(f"{path.name} requires model version {version}.")
    return model


class DemoHandler(BaseHTTPRequestHandler):
    def send_content(self, status, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, dict):
            body = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def local_request(self):
        port = self.server.server_port
        hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        origins = tuple("http://" + host for host in hosts)
        if self.headers.get("Host") not in hosts or self.headers.get("Origin") not in (None, *origins):
            self.send_content(403, {"message": "Use the local demo address shown in the terminal."})
            return False
        return True

    def do_GET(self):
        if not self.local_request():
            return
        if self.path == "/api/scenarios":
            self.send_content(200, {
                "scenarios": [{"id": key, **value} for key, value in self.server.scenarios.items()],
                "learned_available": self.server.model is not None,
                "fields_available": self.server.field_model is not None,
                "checker_scenario": self.server.checker_catalog["scenario_id"],
                "checker_cases": [
                    {"id": key, "title": case["title"]}
                    for key, case in self.server.checker_catalog["cases"].items()
                ],
            })
            return
        assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
        if self.path not in assets:
            self.send_content(404, {"message": "Page not found."})
            return
        filename, content_type = assets[self.path]
        self.send_content(200, (STATIC / filename).read_bytes(), content_type + "; charset=utf-8")

    def do_POST(self):
        if not self.local_request():
            return
        if self.path not in ("/api/mission", "/api/check"):
            self.send_content(404, {"message": "Page not found."})
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Send the mission as JSON.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16000:
                raise ValueError("Request body must be between 1 and 16000 bytes.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Mission input must be an object.")
            if self.path == "/api/check":
                catalog = self.server.checker_catalog
                scenario = self.server.scenarios[catalog["scenario_id"]]
                example = checker_example(scenario, payload.get("case"), catalog)
                self.send_content(200, example)
                return
            scenario_id = payload.get("scenario")
            method = payload.get("method")
            request = payload.get("request")
            if not isinstance(scenario_id, str) or scenario_id not in self.server.scenarios:
                raise ValueError("Choose one of the listed maps.")
            if method not in ("rules", "learned", "both", "fields", "all"):
                raise ValueError("Choose one of the listed NLP methods.")
            if not isinstance(request, str) or not request.strip() or len(request) > 2000:
                raise ValueError("Enter a request of 1 to 2000 characters.")
            scenario = self.server.scenarios[scenario_id]
            maximum_moves = payload.get("maximum_moves")
            if maximum_moves is not None and (type(maximum_moves) is not int or not 0 <= maximum_moves <= 1000):
                raise ValueError("Enter a distance limit from 0 to 1000 grid moves.")
            if method in ("learned", "both", "all") and self.server.model is None:
                raise ValueError("The learned model is unavailable. Run python -m safe_flight.train first.")
            if method in ("fields", "all") and self.server.field_model is None:
                raise ValueError("The field model is unavailable. Run python -m safe_flight.learned_fields first.")

            def learned(text, context):
                return understand_learned(self.server.model, text, context)

            def fields(text, context):
                return understand_fields(self.server.field_model, text, context)

            interpreters = {"rules": understand, "learned": learned, "fields": fields}
            if method in ("both", "all"):
                enabled = ("rules", "learned", "fields") if method == "all" else ("rules", "learned")
                self.send_content(200, {"results": {
                    name: run_classroom_mission(scenario, request, interpreters[name], maximum_moves)
                    for name in enabled
                }})
                return
            self.send_content(200, run_classroom_mission(scenario, request, interpreters[method], maximum_moves))
        except PrototypeLimitError as error:
            self.send_content(400, {"message": str(error), "error": "prototype_limit"})
        except (ValueError, KeyError, TypeError, IndexError, UnicodeError) as error:
            self.send_content(400, {"message": str(error), "error": "invalid_input"})


def main():
    parser = argparse.ArgumentParser(description="Serve the SafeFlight demo on this computer only.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with DemoServer(args.port) as server:
        print(f"SafeFlight local simulation: http://127.0.0.1:{server.server_port}", flush=True)
        print("Requests are not saved. Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
