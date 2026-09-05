# RAG and Wiki Relationship

RAG and the wiki are complementary knowledge layers. RAG preserves evidence and discovery; the wiki stores sourced conclusions and durable extensions.

```mermaid
flowchart LR
    S[Personal sources] --> I[Ingestion and enrichment]
    I --> R[RAG index]
    I --> P[Source provenance]

    R --> E[Raw evidence]
    E --> A[LLM analysis and synthesis]
    P --> A

    A --> AN[Answer with citations]
    A --> WP[Wiki write proposal]
    WP --> V[Validate source IDs and confidence]
    V -->|explicit persistence| W[Wiki conclusions]

    W --> WS[Wiki search]
    WS --> A
    R --> A

    A -.->|new conclusion may extend knowledge| W
```

## Boundaries

- **RAG:** semantic discovery, source text, document metadata, chunk identity, and evidence citations.
- **Wiki:** distilled conclusions, structured facts, links, summaries, and durable extensions.
- **LLM:** interprets evidence and proposes conclusions; it does not erase provenance.
- **Wiki writes:** require known evidence IDs, confidence, and explicit persistence.
