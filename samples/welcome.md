# Welcome to CoraCortex

CoraCortex is a local-first personal knowledge assistant. It ingests your
documents, answers questions through web chat with citations, and maintains
a sourced wiki of durable conclusions.

## Quick Start

1. Install Python 3.11+ and create a virtual environment
2. Install dependencies: `pip install -r requirements.txt`
3. Configure your LLM provider in `config/app.yaml`
4. Run: `python -m src.main`

## Features

- **Document Ingestion** — OneNote exports, Markdown, HTML, email, music tags, photo EXIF
- **RAG Search** — Semantic search over your personal document corpus
- **Wiki Synthesis** — Source-backed conclusions with confidence scoring
- **Skill Plugins** — Calendar, todo, email, web search via LLM tool-calling
- **Web Chat** — Interactive conversation through a local web interface
