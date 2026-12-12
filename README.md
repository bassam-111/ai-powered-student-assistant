# AI-Powered Student Assistant

A study assistant that works **only on notes you supply**: it answers questions
by retrieving the most relevant sentences from your notes, summarises them,
extracts keywords/flashcards, and generates multiple-choice questions from them.

> **Honest scope:** this is *extractive* NLP, not a generative chatbot.
> There is **no OpenAI / LLM API call, no API key, and no network use** in the
> core. Answers are sentences copied verbatim from your notes, ranked with a
> TF-IDF implementation written in pure Python (standard library only, so it
> runs anywhere Python 3.10+ runs — no scikit-learn or numpy required).
> If your notes don't cover a question, it says so instead of inventing an
> answer. The repository name keeps the original "AI-Powered" title; the
> technique is classic information retrieval, described as such throughout.

## Features

- **Extractive question answering** — TF-IDF + cosine similarity over note
  sentences, with a confidence score and an explicit "not in your notes"
  result for unrelated questions.
- **Extractive summarisation** — sentences closest to the notes' TF-IDF
  centroid, returned in original order.
- **MCQ generation** — cloze-style questions: a salient term is blanked out of
  a real note sentence; the three distractors are other salient terms from the
  same notes. Deterministic for a given seed.
- **Keywords & flashcards** — most salient terms, each with a note sentence
  that uses it.
- **Three interfaces over one core:** Python library, CLI, and a web UI
  (standard-library server, plus an optional Flask version with identical
  routes).

## Quick start

No install needed for the core, CLI, or standard-library web server:

```bash
git clone https://github.com/bassam-111/ai-powered-student-assistant.git
cd ai-powered-student-assistant

# Run everything on the bundled sample notes
python -m student_assistant.cli demo

# Ask a question about your own notes
python -m student_assistant.cli ask --file my_notes.txt \
    --question "Where does most photosynthesis take place?"

# Summarise / generate MCQs / keywords (add --json for machine-readable output)
python -m student_assistant.cli summarize --file my_notes.txt --sentences 5
python -m student_assistant.cli mcq --file my_notes.txt --count 5
python -m student_assistant.cli keywords --file my_notes.txt --count 10

# Web UI (standard library only) -> http://127.0.0.1:8000/
python -m student_assistant.web
```

Example output (`demo`, abridged):

```text
Best-matching note sentences (confidence 0.372):
  [0.372] Most photosynthesis takes place inside chloroplasts, which are
          small structures found in plant cells.

1. Plants release oxygen into the atmosphere, and animals depend on that
   oxygen for _____.
   A. chemical   B. respiration   C. photosynthesis   D. cellular
   Answer: B (respiration)
```

### Optional Flask front end + tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # Flask (optional UI) + pytest (tests)
python app.py                     # http://127.0.0.1:5000/
python -m pytest -q               # 19 tests
```

### Library use

```python
from student_assistant import StudyAssistant

assistant = StudyAssistant(open("my_notes.txt", encoding="utf-8").read())
print(assistant.answer_question("What pigment absorbs sunlight?").to_dict())
print(assistant.summarise(3))
print([m.to_dict() for m in assistant.generate_mcqs(5)])
```

### Web API

`POST /api/ask|summarize|mcq|keywords` with a JSON body, e.g.
`{"notes": "...", "question": "..."}` for `ask`,
`{"notes": "...", "sentences": 3}` for `summarize`,
`{"notes": "...", "count": 5, "seed": 42}` for `mcq`.

## Sample notes

[`examples/sample_notes.txt`](examples/sample_notes.txt) is original sample
text written for this project (photosynthesis and respiration), included so
the demo and tests run out of the box. Replace it with your own notes —
plain text or Markdown; lines starting with `#` are treated as headings and
ignored.

## Architecture

```text
ai-powered-student-assistant/
├── student_assistant/
│   ├── text.py    # tokenisation, stopwords, rule-based sentence splitting
│   ├── tfidf.py   # pure-Python TF-IDF vectoriser + cosine similarity
│   ├── core.py    # StudyAssistant: answer_question / summarise /
│   │              #   keywords / flashcards / generate_mcqs
│   ├── cli.py     # argparse CLI (demo, ask, summarize, mcq, keywords)
│   └── web.py     # stdlib HTTP server + shared process_payload() handler
├── app.py         # optional Flask front end, same routes via process_payload
├── examples/sample_notes.txt
├── tests/test_student_assistant.py
├── requirements.txt   # only Flask (optional) + pytest; core has no deps
└── LICENSE            # MIT
```

Flow: notes → sentences → TF-IDF vectors (one per sentence). A question is
vectorised with the same vocabulary/IDF and ranked against sentence vectors by
cosine similarity. Summarisation ranks sentences against the centroid of all
sentence vectors. MCQs pick salient terms (highest summed TF-IDF), blank one
out of its sentence, and draw distractors from the remaining salient terms.

## Limitations

- **Extractive, not generative:** it cannot explain concepts, paraphrase, or
  answer anything that is not already in your notes. Wording of answers and
  questions is your notes' wording.
- **Lexical matching only:** TF-IDF matches shared words, not meaning. A
  question using synonyms with no word overlap with the notes will score low
  or be reported as unanswered. There is no stemming ("cell" ≠ "cells").
- **English-oriented:** stopword list and tokeniser assume English prose.
  Numbers are dropped during tokenisation.
- **Sentence splitting is rule-based:** abbreviations such as "e.g." can cause
  false splits; very short fragments/headings are ignored.
- **MCQ quality varies:** distractors are salient terms from the same notes,
  not guaranteed to be the same part of speech or plausible in context.
  Review generated questions before using them in a real quiz.
- **No persistence or progress tracking:** each run is stateless; nothing is
  stored between sessions.
- Short notes yield few or no MCQs (distinct answers plus three distractors
  each are required); the tool returns fewer questions rather than padding.

## Tests

19 pytest tests cover tokenisation, sentence splitting, TF-IDF weighting,
cosine bounds, verbatim-answer guarantees, unanswered-question behaviour,
summary ordering, keyword/flashcard consistency, MCQ well-formedness and
determinism, the web payload handler, the CLI, and the Flask app (skipped if
Flask is not installed).

## License

MIT — see [LICENSE](LICENSE).
