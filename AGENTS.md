# Agent notes

Before adding or changing a plugin or orchestrator, read the
"Rules for any new plugin or orchestrator" section in
[docs/PLUGIN-GUIDE.md](docs/PLUGIN-GUIDE.md#design-philosophy-families-3-and-4).

Summary:

- Code first, LLM second. Code owns facts, structure, and state.
- If an LLM writes prose from specific facts and you see it adding, dropping,
  or misrepresenting things (e.g. invented stops or attractions in the
  road-trip plugin), either render that part in code or add a verification
  round-trip: a separate, minimal LLM call (no tools, no history, no extra
  context) that checks the written output against the source input.
- Never pass a code-rendered answer back to the LLM to rephrase.
