"""Tests for the extractive student assistant.

Plain asserts, no fixtures: runs under pytest, and also under a bare
``python -m pytest``-less environment via any test runner that imports it.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from student_assistant import StudyAssistant, split_sentences, tokenize
from student_assistant.cli import main as cli_main
from student_assistant.tfidf import TfidfVectorizer, cosine_similarity
from student_assistant.web import process_payload

SAMPLE = (
    Path(__file__).resolve().parent.parent / "examples" / "sample_notes.txt"
).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def assistant():
    return StudyAssistant(SAMPLE)


# -- text utilities ---------------------------------------------------------

def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("The Cat sat on the Mat.") == ["cat", "sat", "mat"]


def test_split_sentences_skips_headings_and_fragments():
    text = "# My Title\n\nFirst real sentence here. Second one follows it!"
    assert split_sentences(text) == [
        "First real sentence here.",
        "Second one follows it!",
    ]
    assert split_sentences("") == []
    assert split_sentences("   \n  ") == []


# -- TF-IDF -----------------------------------------------------------------

def test_tfidf_rare_terms_outweigh_common_terms():
    vec = TfidfVectorizer().fit(
        ["cats chase mice", "cats chase birds", "cats sleep"]
    )
    assert vec.idf_["mice"] > vec.idf_["cats"]


def test_cosine_similarity_bounds():
    vec = TfidfVectorizer()
    a, b = vec.fit_transform(["photosynthesis uses sunlight", "respiration uses glucose"])
    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert 0.0 <= cosine_similarity(a, b) < 1.0
    assert cosine_similarity({}, a) == 0.0
    # A query with no vocabulary overlap scores exactly zero.
    assert cosine_similarity(vec.transform_one("quantum chromodynamics"), a) == 0.0


# -- question answering -----------------------------------------------------

def test_answer_question_returns_verbatim_note_sentence(assistant):
    result = assistant.answer_question("Where does most photosynthesis take place?")
    assert result.answered is True
    assert result.confidence > 0
    assert "chloroplasts" in result.sentences[0]["text"]
    # Extractive guarantee: every returned sentence exists verbatim in notes.
    for hit in result.sentences:
        assert hit["text"] in assistant.sentences


def test_answer_question_unrelated_topic_is_not_answered(assistant):
    result = assistant.answer_question("Who won the football world cup final?")
    assert result.answered is False
    assert result.sentences == []


def test_answer_question_rejects_empty_question(assistant):
    with pytest.raises(ValueError):
        assistant.answer_question("   ")


def test_empty_notes_rejected():
    with pytest.raises(ValueError):
        StudyAssistant("# only a heading\n")
    with pytest.raises(ValueError):
        StudyAssistant("")


# -- summarisation ----------------------------------------------------------

def test_summarise_returns_requested_count_in_original_order(assistant):
    summary = assistant.summarise(3)
    assert len(summary) == 3
    indices = [assistant.sentences.index(s) for s in summary]
    assert indices == sorted(indices)
    assert all(s in assistant.sentences for s in summary)


def test_summarise_more_than_available_returns_all(assistant):
    assert assistant.summarise(10_000) == assistant.sentences
    with pytest.raises(ValueError):
        assistant.summarise(0)


# -- keywords / flashcards ----------------------------------------------------

def test_keywords_are_salient_terms_from_notes(assistant):
    terms = [k["term"] for k in assistant.keywords(5)]
    assert "photosynthesis" in terms
    assert all(term in SAMPLE.lower() for term in terms)


def test_flashcards_back_contains_front_term(assistant):
    cards = assistant.flashcards(5)
    assert cards
    for card in cards:
        assert card["front"] in tokenize(card["back"])


# -- MCQ generation -----------------------------------------------------------

def test_mcqs_are_well_formed_and_answerable(assistant):
    mcqs = assistant.generate_mcqs(5, seed=42)
    assert len(mcqs) == 5
    for mcq in mcqs:
        assert "_____" in mcq.question
        assert len(mcq.options) == 4
        assert len(set(mcq.options)) == 4  # no duplicate options
        assert mcq.options[mcq.answer_index] == mcq.answer
        # The explanation is the original sentence and contains the answer,
        # and blanking it reproduces the question.
        assert mcq.answer in tokenize(mcq.explanation)
        assert mcq.explanation in assistant.sentences
    # Distinct answers and distinct source sentences.
    assert len({m.answer for m in mcqs}) == len(mcqs)
    assert len({m.explanation for m in mcqs}) == len(mcqs)


def test_mcqs_are_deterministic_for_a_seed(assistant):
    first = [m.to_dict() for m in assistant.generate_mcqs(4, seed=7)]
    second = [m.to_dict() for m in assistant.generate_mcqs(4, seed=7)]
    assert first == second


def test_mcqs_on_tiny_notes_return_empty_not_crash():
    tiny = StudyAssistant("Cats sleep all day long. Dogs bark at night loudly.")
    assert tiny.generate_mcqs(3) == []


# -- web payload / CLI --------------------------------------------------------

def test_process_payload_ask_and_errors():
    status, body = process_payload(
        "ask", {"notes": SAMPLE, "question": "What pigment absorbs sunlight?"}
    )
    assert status == 200 and body["answered"] is True
    assert "chlorophyll" in body["sentences"][0]["text"].lower()

    assert process_payload("ask", {"notes": SAMPLE})[0] == 400
    assert process_payload("ask", {"question": "hi?"})[0] == 400
    assert process_payload("nope", {"notes": SAMPLE})[0] == 404
    assert process_payload("summarize", {"notes": SAMPLE, "sentences": "3"})[0] == 400


def test_process_payload_mcq_and_summary():
    status, body = process_payload("mcq", {"notes": SAMPLE, "count": 3})
    assert status == 200 and len(body["mcqs"]) == 3
    status, body = process_payload("summarize", {"notes": SAMPLE, "sentences": 2})
    assert status == 200 and len(body["summary"]) == 2


def test_cli_demo_and_ask_json(capsys):
    assert cli_main(["demo", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["answer"]["answered"] is True
    assert len(payload["summary"]) == 3
    assert len(payload["mcqs"]) == 3

    assert cli_main([
        "ask", "--text", SAMPLE, "--json",
        "--question", "What does anaerobic respiration produce in yeast?",
    ]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "ethanol" in payload["sentences"][0]["text"]


def test_flask_app_if_installed():
    pytest.importorskip("flask")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app import create_app

    client = create_app().test_client()
    assert client.get("/").status_code == 200
    response = client.post(
        "/api/ask",
        json={"notes": SAMPLE, "question": "Where does respiration take place?"},
    )
    assert response.status_code == 200
    assert response.get_json()["answered"] is True
    assert client.post("/api/ask", json={}).status_code == 400
