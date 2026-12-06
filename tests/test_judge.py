import pytest

from src import judge

VERDICT = judge.Judgment(
    answers_request=5,
    supported_by_results=True,
    missing_or_incomplete=[],
    explanation="Supported.",
)


class FakeJudge:
    def __init__(self):
        self.config = None
        self.schema = None
        self.method = None
        self.text = None

    def with_structured_output(self, schema, method):
        self.schema, self.method = schema, method
        return self

    def invoke(self, messages):
        self.text = messages[1].content
        return VERDICT


@pytest.fixture
def state(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    return {
        "user_request": "Describe the image",
        "results": {"vision_agent": "A white dog"},
        "final_report": "The image shows a white dog.",
    }


def test_judge_uses_groq_and_sees_results(monkeypatch, state):
    fake = FakeJudge()

    def load(**config):
        fake.config = config
        return fake

    monkeypatch.setattr(judge, "load_llm", load)

    assert judge.judge_report(state) is VERDICT
    assert fake.config == {"provider": "groq", "model": judge.JUDGE_MODEL, "temperature": 0, "max_tokens": 900}
    assert fake.schema is judge.Judgment
    assert fake.method == "json_schema"
    assert fake.text == (
        "User request:\nDescribe the image\n\n"
        "vision_agent:\nA white dog\n\n"
        "Final report:\nThe image shows a white dog."
    )


def test_judge_requires_a_report(state):
    state["final_report"] = ""
    with pytest.raises(ValueError, match="final report"):
        judge.judge_report(state)


def test_judge_refuses_the_agents_provider(monkeypatch, state):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    with pytest.raises(ValueError, match="different"):
        judge.judge_report(state)