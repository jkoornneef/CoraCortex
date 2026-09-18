from src.rag.search import RAGSearch


class FakeVectorStore:
    def query(self, **kwargs):
        # Multiple conditions should be combined with $and
        assert kwargs["where"] == {"$and": [{"source_type": "local"}, {"section": "travel"}]}
        return {
            "documents": [["Aruba travel evidence"]],
            "metadatas": [[{
                "file_name": "trip.md",
                "file_path": "kb/trip.md",
                "source_type": "local",
                "section": "travel",
                "doc_id": 7,
                "chunk_index": 2,
            }]],
            "distances": [[0.12]],
        }


def test_search_returns_filtered_provenance():
    search = RAGSearch(FakeVectorStore(), metadata_db=None)

    results = search.search(
        "Aruba",
        source_type="local",
        filters={"section": "travel"},
    )

    assert results == [{
        "content": "Aruba travel evidence",
        "score": 0.12,
        "file_name": "trip.md",
        "source_path": "kb/trip.md",
        "source_type": "local",
        "plugin_id": None,
        "doc_id": 7,
        "chunk_index": 2,
        "evidence_id": "7:2",
        "plugin_metadata": {
            "notebook": None,
            "section": "travel",
            "page": None,
        },
    }]