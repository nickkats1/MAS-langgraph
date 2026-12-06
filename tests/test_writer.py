from src.nodes import writer
from src.prompts import WRITER_PROMPT


def test_writer_sees_request_and_every_result(fake_writer_llm):
    state = {
        "user_request": "summarise",
        "results": {"audio_agent": "spoken words", "research_agent": "web facts"},
    }
    assert writer.writer_node(state) == {"final_report": "a short report"}
    system, human = fake_writer_llm.messages
    assert system.content == WRITER_PROMPT
    assert human.content == (
        "User request:\nsummarise\n\n"
        "audio_agent:\nspoken words\n\n"
        "research_agent:\nweb facts"
    )


def test_writer_with_no_results(fake_writer_llm):
    writer.writer_node({"user_request": "hi", "results": {}})
    assert fake_writer_llm.messages[1].content == "User request:\nhi"