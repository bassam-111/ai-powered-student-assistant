"""Optional Flask front end.

The core project needs no dependencies (see ``python -m student_assistant.web``
for a standard-library server with identical behaviour). If Flask is installed
(``pip install -r requirements.txt``) you can instead run:

    python app.py            # http://127.0.0.1:5000/

Routes delegate to ``student_assistant.web.process_payload`` so the two
servers cannot drift apart.
"""

from __future__ import annotations

import sys

from student_assistant.web import index_html, process_payload


def create_app():
    try:
        from flask import Flask, jsonify, request
    except ImportError as exc:  # pragma: no cover - exercised only w/o Flask
        raise RuntimeError(
            "Flask is not installed. Run: pip install -r requirements.txt\n"
            "Or use the dependency-free server: python -m student_assistant.web"
        ) from exc

    app = Flask(__name__)

    @app.get("/")
    def index():
        return index_html()

    @app.post("/api/<action>")
    def api(action: str):
        status, result = process_payload(action, request.get_json(silent=True) or {})
        return jsonify(result), status

    return app


if __name__ == "__main__":
    try:
        create_app().run(host="127.0.0.1", port=5000)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2) from exc
