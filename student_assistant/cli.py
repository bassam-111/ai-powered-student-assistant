"""Command-line interface.

Examples:
    python -m student_assistant.cli demo
    python -m student_assistant.cli ask --file examples/sample_notes.txt \
        --question "Where does photosynthesis take place?"
    python -m student_assistant.cli summarize --file my_notes.txt --sentences 5
    python -m student_assistant.cli mcq --file my_notes.txt --count 5 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import StudyAssistant

_SAMPLE = Path(__file__).resolve().parent.parent / "examples" / "sample_notes.txt"


def _load_notes(args: argparse.Namespace) -> str:
    if getattr(args, "text", None):
        return args.text
    if getattr(args, "file", None):
        return Path(args.file).read_text(encoding="utf-8")
    if _SAMPLE.exists():
        return _SAMPLE.read_text(encoding="utf-8")
    raise SystemExit("no notes supplied: pass --file PATH or --text '...'")


def _emit(payload, as_json: bool, render) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        render(payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="student-assistant",
        description="Extractive QA, summarisation and MCQ generation over your own notes. "
        "No generative model or external API is used.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_notes(p: argparse.ArgumentParser) -> None:
        p.add_argument("--file", help="path to a .txt/.md notes file")
        p.add_argument("--text", help="notes supplied directly as text")
        p.add_argument("--json", action="store_true", help="output JSON")

    p_ask = sub.add_parser("ask", help="answer a question from the notes")
    add_notes(p_ask)
    p_ask.add_argument("--question", required=True)
    p_ask.add_argument("--top-k", type=int, default=3)

    p_sum = sub.add_parser("summarize", help="extractive summary of the notes")
    add_notes(p_sum)
    p_sum.add_argument("--sentences", type=int, default=3)

    p_mcq = sub.add_parser("mcq", help="generate cloze-style MCQs from the notes")
    add_notes(p_mcq)
    p_mcq.add_argument("--count", type=int, default=5)
    p_mcq.add_argument("--seed", type=int, default=42)

    p_kw = sub.add_parser("keywords", help="list salient terms and flashcards")
    add_notes(p_kw)
    p_kw.add_argument("--count", type=int, default=10)

    p_demo = sub.add_parser("demo", help="run all features on the bundled sample notes")
    p_demo.add_argument("--json", action="store_true", help="output JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        assistant = StudyAssistant(_load_notes(args))

        if args.command == "ask":
            result = assistant.answer_question(args.question, top_k=args.top_k)
            _emit(result.to_dict(), args.json, lambda r: _print_answer(r))
        elif args.command == "summarize":
            summary = assistant.summarise(args.sentences)
            _emit({"summary": summary}, args.json,
                  lambda r: print(" ".join(r["summary"])))
        elif args.command == "mcq":
            mcqs = [m.to_dict() for m in assistant.generate_mcqs(args.count, seed=args.seed)]
            _emit({"mcqs": mcqs}, args.json, lambda r: _print_mcqs(r["mcqs"]))
        elif args.command == "keywords":
            payload = {
                "keywords": assistant.keywords(args.count),
                "flashcards": assistant.flashcards(args.count),
            }
            _emit(payload, args.json, lambda r: _print_keywords(r))
        elif args.command == "demo":
            payload = {
                "note": "Bundled sample notes (examples/sample_notes.txt).",
                "answer": assistant.answer_question(
                    "Where does most photosynthesis take place?"
                ).to_dict(),
                "summary": assistant.summarise(3),
                "keywords": assistant.keywords(8),
                "mcqs": [m.to_dict() for m in assistant.generate_mcqs(3)],
            }
            _emit(payload, args.json, lambda r: _print_demo(r))
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _print_answer(result: dict) -> None:
    if not result["answered"]:
        print("The notes do not appear to answer that question "
              f"(best match score {result['confidence']}).")
        return
    print(f"Best-matching note sentences (confidence {result['confidence']}):")
    for hit in result["sentences"]:
        print(f"  [{hit['score']}] {hit['text']}")


def _print_mcqs(mcqs: list[dict]) -> None:
    if not mcqs:
        print("Not enough material in the notes to build MCQs.")
        return
    for i, mcq in enumerate(mcqs, 1):
        print(f"\n{i}. {mcq['question']}")
        for j, option in enumerate(mcq["options"]):
            print(f"   {'ABCD'[j]}. {option}")
        print(f"   Answer: {'ABCD'[mcq['answer_index']]} ({mcq['answer']})")


def _print_keywords(payload: dict) -> None:
    print("Keywords:", ", ".join(k["term"] for k in payload["keywords"]))
    for card in payload["flashcards"]:
        print(f"  {card['front']}: {card['back']}")


def _print_demo(payload: dict) -> None:
    print(payload["note"], "\n")
    _print_answer(payload["answer"])
    print("\nSummary:")
    print(" ".join(payload["summary"]))
    print("\nKeywords:", ", ".join(k["term"] for k in payload["keywords"]))
    _print_mcqs(payload["mcqs"])


if __name__ == "__main__":
    raise SystemExit(main())
