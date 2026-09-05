from dataclasses import dataclass

from src.rag.search import EvidenceBundle, RAGSearch


class EmptyVectorStore:
    def query(self, **kwargs):
        return {"documents": [[]], "metadatas": [[]], "distances": [[]]}


@dataclass
class WikiPage:
    content: str
    title: str
    relative_path: str
    page_type: str


class FakeWikiStore:
    def search(self, query, limit):
        assert query == "Aruba"
        assert limit == 3
        return [WikiPage("Three visits", "Aruba visits", "travel/aruba.md", "travel")]


def test_wiki_and_rag_evidence_remain_separate():
    bundle = RAGSearch(EmptyVectorStore(), metadata_db=None).search_with_wiki(
        "Aruba", top_k=3, wiki_store=FakeWikiStore()
    )

    assert isinstance(bundle, EvidenceBundle)
    assert bundle.rag == []
    assert bundle.wiki == [{
        "content": "Three visits",
        "title": "Aruba visits",
        "source_path": "travel/aruba.md",
        "page_type": "travel",
        "evidence_type": "wiki_conclusion",
        "evidence_id": "wiki:travel:aruba",
    }]