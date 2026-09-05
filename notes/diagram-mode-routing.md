# Mode-Aware Model Selection

Interaction mode, input modality, and processing tier are separate decisions.

```mermaid
flowchart TD
    Q[Incoming request] --> F[Fast analysis route]
    F --> X[ExecutionPlan]

    X --> MODE{Mode}
    X --> MOD{Input modality}
    X --> TIER{Processing tier}

    MODE -->|chat| CHAT[Conversation response]
    MODE -->|process| PROC[Ingestion or transformation task]
    MODE -->|vision| VIS[Image understanding]
    MODE -->|speech| AUD[Speech recognition or audio understanding]
    MODE -->|video| VID[Frame and video understanding]
    MODE -->|automation| AUTO[Tool or external action]

    MOD -->|text| TXT[Text context]
    MOD -->|document| DOC[Document context]
    MOD -->|image| IMG[Image attachment]
    MOD -->|audio| A[Audio attachment]
    MOD -->|video| V[Video attachment]
    MOD -->|structured| STR[Structured data]

    TIER -->|fast| FM[Low-latency local model]
    TIER -->|standard| SM[General synthesis model]
    TIER -->|complex| CM[Vision, video, speech, or reasoning model]

    CHAT --> SM
    PROC --> SM
    VIS --> CM
    AUD --> CM
    VID --> CM
    AUTO --> CM
```

## Routing rule

The fast route always creates the plan first. The plan then selects the route
appropriate to the mode, modality, and complexity. A mode can override the
normal text route when an image, audio, or video attachment is present.
