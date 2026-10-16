from pathlib import Path

from src.config import AppConfig, TaskCategory
from src.llm.modality import InputModality, InteractionMode, ModelRoute, ProcessingTier
from src.llm.model_router import ModelRouter
from src.query.analyzer import QueryAnalyzer
from src.response.generator import ResponseGenerator


class FakeModel:
    def __init__(self, response):
        self.response = response
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.response


def routed_config():
    return AppConfig(model_routes={
        "analysis": ModelRoute("fake-analysis", "quick", ProcessingTier.FAST),
        "synthesis": ModelRoute("fake-synthesis", "strong", ProcessingTier.STANDARD),
        "vision": ModelRoute("fake-vision", "image", ProcessingTier.COMPLEX),
        "speech": ModelRoute("fake-speech", "audio", ProcessingTier.COMPLEX),
        "video": ModelRoute("fake-video", "movie", ProcessingTier.COMPLEX),
    })


def test_task_categories_keep_analysis_and_synthesis_routes_distinct():
    router = ModelRouter(routed_config())

    assert router.get_model(TaskCategory.INTENT_DETECTION).provider == "fake-analysis"
    assert router.get_model(TaskCategory.SUMMARIZATION).model == "strong"
    assert router.get_model(TaskCategory.ENTITY_EXTRACTION).model == "strong"
    assert router.get_route(InteractionMode.VISION, InputModality.IMAGE).model == "image"
    assert router.get_route(InteractionMode.SPEECH, InputModality.AUDIO).model == "audio"
    assert router.get_route(InteractionMode.VIDEO, InputModality.VIDEO).model == "movie"


def test_execution_plan_synthesis_uses_stronger_configured_route():
    analysis_model = FakeModel('{"search_type": "document_search"}')
    synthesis_model = FakeModel("answer [1:1]")
    router = ModelRouter(routed_config(), fake_models={
        ("fake-analysis", "quick"): analysis_model,
        ("fake-synthesis", "strong"): synthesis_model,
    })
    analyzed = QueryAnalyzer(router).analyze("Where is my note?")

    # ``_answer_impl`` builds its own execution plan for generation and
    # stamps the SYNTHESIS route on it (the three non-greeting ``exec_plan``
    # sites in main.py); the analyzer's plan carries the analysis route by
    # design — see ``test_analyzer_returns_mapping_compatible_plan_...`` —
    # and feeding that straight into ``generate()`` was the stale wiring
    # this test used to rely on before the generator started honouring
    # ``execution_plan.model_route`` (which it must, so the tool allow-list
    # and the model cannot disagree).
    from dataclasses import replace

    plan = replace(
        analyzed,
        model_route=routed_config().model_routes["synthesis"],
        processing_tier=ProcessingTier.STANDARD,
    )

    answer = ResponseGenerator(router, rag_search=None).generate(
        "Where is my note?",
        [{"evidence_id": "1:1", "source_path": "note.md", "content": "Here."}],
        "document_search",
        execution_plan=plan,
    )

    assert answer == "answer [1:1]"
    assert len(analysis_model.prompts) == 1
    assert len(synthesis_model.prompts) == 1


def test_analyzer_returns_mapping_compatible_plan_using_fast_analysis_model():
    analysis_model = FakeModel('{"search_type": "document_search", "keywords_to_search": ["Aruba"]}')
    router = ModelRouter(
        routed_config(),
        fake_models={("fake-analysis", "quick"): analysis_model},
    )

    plan = QueryAnalyzer(router).analyze("When did we visit Aruba?")

    assert plan["search_type"] == "document_search"
    assert plan.interaction_mode == InteractionMode.CHAT
    assert plan.input_modality == InputModality.TEXT
    assert plan.processing_tier == ProcessingTier.FAST
    assert plan.model_route == routed_config().model_routes["analysis"]
    assert len(analysis_model.prompts) == 1


def test_analyzer_classifies_representative_modes_with_offline_fake():
    fake = FakeModel('{"search_type": "document_search"}')
    router = ModelRouter(routed_config(), fake_models={("fake-analysis", "quick"): fake})
    analyzer = QueryAnalyzer(router)

    cases = {
        "chat about my notes": InteractionMode.CHAT,
        "process this document": InteractionMode.PROCESS,
        "describe this photo": InteractionMode.VISION,
        "transcribe this voice recording": InteractionMode.SPEECH,
        "summarize this video clip": InteractionMode.VIDEO,
        "": InteractionMode.UNKNOWN,
    }
    for query, expected_mode in cases.items():
        assert analyzer.analyze(query).interaction_mode == expected_mode


def test_yaml_routes_support_legacy_model_names(tmp_path: Path):
    config_path = tmp_path / "app.yaml"
    config_path.write_text(
        "models:\n"
        "  intent_detection: {provider: legacy-analysis, model: quick}\n"
        "  summarization: {provider: legacy-synthesis, model: strong}\n",
        encoding="utf-8",
    )

    config = AppConfig.from_file(str(config_path))

    assert config.model_routes["analysis"].provider == "legacy-analysis"
    assert config.model_routes["synthesis"].model == "strong"