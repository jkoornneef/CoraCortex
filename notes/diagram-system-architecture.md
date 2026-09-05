# CoraCortex System Architecture

```mermaid
flowchart TB
    subgraph Channels[Communication channels]
        WEB[Web HTTP chat]
        EMAIL[Email chat - future]
        OTHER[Slack, Discord, SMS - future]
    end

    subgraph Conversation[Central conversation service]
        CS[Profile and conversation state]
        ORCH[Request orchestration]
    end

    subgraph Intelligence[Intelligence pipeline]
        ANALYZE[Fast analysis model]
        PLAN[ExecutionPlan]
        RETRIEVE[RAG and wiki retrieval]
        SKILLS[Skills and tools]
        SYNTH[Stronger synthesis model]
        CITE[Cited response]
        PROPOSE[Controlled wiki proposal]
    end

    subgraph Knowledge[Knowledge stores]
        SOURCES[OneNote and local files]
        INGEST[Plugin ingestion]
        SQLITE[SQLite metadata and task state]
        CHROMA[Chroma vector evidence]
        WIKI[Markdown wiki conclusions]
    end

    subgraph Operations[Operations]
        TASKS[Task store]
        CRON[Cron scheduler]
    end

    WEB --> CS
    EMAIL --> CS
    OTHER --> CS
    CS --> ORCH
    ORCH --> ANALYZE
    ANALYZE --> PLAN
    PLAN --> RETRIEVE
    PLAN --> SKILLS
    RETRIEVE --> SYNTH
    SKILLS --> SYNTH
    SYNTH --> CITE
    SYNTH --> PROPOSE
    CITE --> CS
    PROPOSE --> WIKI

    SOURCES --> INGEST
    INGEST --> SQLITE
    INGEST --> CHROMA
    WIKI --> RETRIEVE
    CHROMA --> RETRIEVE

    TASKS --> CRON
    CRON --> INGEST
    CRON --> SKILLS
    SQLITE --> CS
```

## Ownership

- Channels handle transport only.
- Conversation state owns profile, conversation, and message continuity.
- The fast model plans; retrieval and skills gather context; the stronger model synthesizes.
- RAG stores evidence; the wiki stores sourced conclusions.
- Tasks and the scheduler run repeatable background operations.
