# Two-Stage LLM Request Flow

This is the normal conversational path: a fast model interprets the request, then a stronger model produces the grounded result.

```mermaid
flowchart TD
    U[User message] --> A[Fast analysis model]
    A --> P[Validated ExecutionPlan]

    P --> M{Interaction mode}
    M -->|chat| R[Retrieve context]
    M -->|process| T[Create or run task]
    M -->|vision| V[Vision handler]
    M -->|speech| S[Speech handler]
    M -->|video| D[Video handler]

    R --> E[Evidence bundle]
    T --> E
    V --> E
    S --> E
    D --> E

    E --> L[Stronger synthesis or modality model]
    L --> C[Cited answer]
    L --> W[Optional sourced wiki proposal]

    W --> Q{Explicitly approved?}
    Q -->|yes| WK[Write wiki conclusion]
    Q -->|no| X[Keep proposal only]
```

## Stages

1. The fast route classifies the request and creates a validated execution plan.
2. Retrieval, task execution, or modality handlers gather context.
3. The stronger route synthesizes the result and preserves citations.
4. Wiki persistence is optional and explicitly controlled.
