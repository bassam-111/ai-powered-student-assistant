"""Dependency-free web UI / JSON API using only the standard library.

Run:  python -m student_assistant.web [--port 8000]
Then open http://127.0.0.1:8000/

API:  POST /api/ask|summarize|mcq|keywords   {"notes": "...", ...}
A Flask version of the same routes lives in app.py at the repo root; both
delegate to :func:`process_payload`, so behaviour cannot drift apart.
"""

from __future__ import annotations

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .core import StudyAssistant

MAX_BODY_BYTES = 200_000
_SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "sample_notes.txt"


def process_payload(action: str, payload: dict) -> tuple[int, dict]:
    """Pure request handler shared by the stdlib server and the Flask app.

    Returns ``(http_status, json_dict)``.
    """
    if not isinstance(payload, dict):
        return 400, {"error": "JSON object body required"}
    notes = payload.get("notes", "")
    if not isinstance(notes, str) or not notes.strip():
        return 400, {"error": "field 'notes' (non-empty text) is required"}
    try:
        assistant = StudyAssistant(notes)
        if action == "ask":
            question = payload.get("question", "")
            if not isinstance(question, str) or not question.strip():
                return 400, {"error": "field 'question' is required"}
            return 200, assistant.answer_question(question).to_dict()
        if action == "summarize":
            count = _positive_int(payload.get("sentences", 3), "sentences")
            return 200, {"summary": assistant.summarise(count)}
        if action == "mcq":
            count = _positive_int(payload.get("count", 5), "count")
            seed = payload.get("seed", 42)
            if not isinstance(seed, int):
                return 400, {"error": "field 'seed' must be an integer"}
            return 200, {"mcqs": [m.to_dict() for m in assistant.generate_mcqs(count, seed=seed)]}
        if action == "keywords":
            count = _positive_int(payload.get("count", 10), "count")
            return 200, {
                "keywords": assistant.keywords(count),
                "flashcards": assistant.flashcards(count),
            }
        return 404, {"error": f"unknown action: {action}"}
    except ValueError as exc:
        return 400, {"error": str(exc)}


def _positive_int(value, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"field '{field_name}' must be a positive integer")
    return min(value, 50)


def index_html() -> str:
    sample = ""
    if _SAMPLE.exists():
        sample = html.escape(_SAMPLE.read_text(encoding="utf-8"))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Student Assistant (extractive, offline)</title></head>
<body>
<h1>Student Assistant</h1>
<p>Extractive QA, summarisation and MCQs over <em>your own notes</em>.
No generative model and no external API: answers are sentences copied
verbatim from the text below.</p>
<label>Notes<br><textarea id="notes" rows="14" cols="90">{sample}</textarea></label>
<br>
<label>Question <input id="question" size="60"
  value="Where does most photosynthesis take place?"></label>
<br>
<button onclick="run('ask')">Ask</button>
<button onclick="run('summarize')">Summarize</button>
<button onclick="run('mcq')">Generate MCQs</button>
<button onclick="run('keywords')">Keywords</button>
<pre id="out"></pre>
<script>
async function run(action) {{
  const body = {{notes: document.getElementById('notes').value,
                 question: document.getElementById('question').value}};
  const res = await fetch('/api/' + action, {{method: 'POST',
    headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(body)}});
  document.getElementById('out').textContent =
    JSON.stringify(await res.json(), null, 2);
}}
</script>
</body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 (http.server API)
        if self.path in ("/", "/index.html"):
            self._send(200, index_html().encode(), "text/html; charset=utf-8")
        else:
            self._send(404, b'{"error": "not found"}', "application/json")

    def do_POST(self):  # noqa: N802
        if not self.path.startswith("/api/"):
            self._send(404, b'{"error": "not found"}', "application/json")
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send(413, b'{"error": "body missing or too large"}', "application/json")
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send(400, b'{"error": "invalid JSON"}', "application/json")
            return
        status, result = process_payload(self.path.removeprefix("/api/"), payload)
        self._send(status, json.dumps(result).encode(), "application/json")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep the console quiet
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    print(f"Serving on http://{args.host}:{args.port}/  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
