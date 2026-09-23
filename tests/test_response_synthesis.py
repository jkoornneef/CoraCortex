import json

import pytest

from src.response.generator import ResponseGenerator, WikiWriteProposal


class FakeModel:
    def __init__(self, response):
        self.response = response
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.response


class FakeRouter:
    def __init__(self, model):
        self.model = model

    def get_model(self, task):
        return self.model


class FakeWikiStore:
    def __init__(self):
        self.kwargs = None

    def write_page(self, **kwargs):
        self.kwargs = kwargs
        return kwargs


def evidence():
    return [{
        "evidence_id": "7:2",
        "source_path": "kb/trip.md",
        "file_name": "trip.md",
        "content": "We visited Aruba in 2024.",
    }]


def test_synthesis_adds_sources_when_model_omits_citations():
    generator = ResponseGenerator(FakeRouter(FakeModel("You visited Aruba.")), rag_search=None)

    answer = generator.generate("When did we visit Aruba?", evidence(), "document_search")

    assert "You visited Aruba." in answer
    assert "Sources: [7:2]" in answer
    assert "[7:2]" in generator.model_router.model.prompts[0]


def test_wiki_proposal_requires_known_sources_and_can_be_persisted():
    model = FakeModel(json.dumps({
        "page_type": "travel",
        "slug": "aruba-visits",
        "title": "Aruba visits",
        "content": "We visited Aruba in 2024.",
        "sources": ["7:2"],
        "confidence": 0.92,
        "tags": ["travel", "aruba"],
    }))
    generator = ResponseGenerator(FakeRouter(model), rag_search=None)

    proposal = generator.propose_wiki_write("When did we visit Aruba?", "In 2024.", evidence())
    assert isinstance(proposal, WikiWriteProposal)
    assert proposal.sources == ("7:2",)

    wiki = FakeWikiStore()
    generator.persist_wiki_proposal(wiki, proposal)
    assert wiki.kwargs["sources"] == ["7:2"]
    assert wiki.kwargs["metadata"]["confidence"] == 0.92


def test_wiki_proposal_rejects_unknown_sources():
    model = FakeModel(json.dumps({
        "page_type": "travel",
        "slug": "aruba-visits",
        "title": "Aruba visits",
        "content": "Unsupported conclusion.",
        "sources": ["invented"],
        "confidence": 0.9,
    }))
    generator = ResponseGenerator(FakeRouter(model), rag_search=None)

    with pytest.raises(ValueError, match="known evidence IDs"):
        generator.propose_wiki_write("Question", "Answer", evidence())


def test_wiki_proposal_normalizes_and_deduplicates_sources_and_tags():
    model = FakeModel(json.dumps({
        "page_type": "travel",
        "slug": "aruba-visits",
        "title": "Aruba visits",
        "content": "We visited Aruba in 2024.",
        "sources": [" [7:2] ", "7:2", "  "],
        "confidence": 0.9,
        "tags": [" Travel ", "travel", "[Aruba]", ""],
    }))
    generator = ResponseGenerator(FakeRouter(model), rag_search=None)

    proposal = generator.propose_wiki_write("Question", "Answer", evidence())

    assert proposal.sources == ("7:2",)
    assert proposal.tags == ("travel", "aruba")


@pytest.mark.parametrize("field", ["sources", "tags"])
def test_wiki_proposal_rejects_scalar_collections(field):
    payload = {
        "page_type": "travel",
        "slug": "aruba-visits",
        "title": "Aruba visits",
        "content": "We visited Aruba in 2024.",
        "sources": ["7:2"],
        "confidence": 0.9,
        "tags": [],
    }
    payload[field] = "7:2" if field == "sources" else "travel"
    generator = ResponseGenerator(FakeRouter(FakeModel(json.dumps(payload))), rag_search=None)

    with pytest.raises(ValueError, match=f"{field} must be a list"):
        generator.propose_wiki_write("Question", "Answer", evidence())


def test_wiki_proposal_uses_safe_page_type_and_title_slug_fallbacks():
    model = FakeModel(json.dumps({
        "page_type": "../../unsafe category",
        "slug": "!!!",
        "title": "Aruba Travel Notes",
        "content": "We visited Aruba in 2024.",
        "sources": ["7:2"],
        "confidence": 0.9,
    }))
    generator = ResponseGenerator(FakeRouter(model), rag_search=None)

    proposal = generator.propose_wiki_write("Question", "Answer", evidence())

    assert proposal.page_type == "reference"
    assert proposal.slug == "aruba-travel-notes"


@pytest.mark.parametrize("field, value, message", [
    ("title", "x" * 201, "title exceeds maximum length"),
    ("content", "x" * 20_001, "content exceeds maximum length"),
])
def test_wiki_proposal_rejects_oversized_text(field, value, message):
    payload = {
        "page_type": "travel",
        "slug": "aruba-visits",
        "title": "Aruba visits",
        "content": "We visited Aruba in 2024.",
        "sources": ["7:2"],
        "confidence": 0.9,
    }
    payload[field] = value
    generator = ResponseGenerator(FakeRouter(FakeModel(json.dumps(payload))), rag_search=None)

    with pytest.raises(ValueError, match=message):
        generator.propose_wiki_write("Question", "Answer", evidence())