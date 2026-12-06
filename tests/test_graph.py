from datetime import date

from src import graph


def test_status_lists_files_and_results():
    state = {"user_request": "q", "image_path": "dog.jpg", "results": {"vision_agent": "a dog"}}
    assert graph.status(state) == (
        "User request: q\n"
        "Audio file: none\n"
        "Image file: dog.jpg\n"
        "audio_agent result: not yet\n"
        "vision_agent result: a dog\n"
        "research_agent result: not yet"
    )


def test_supervisor_follows_router_and_passes_task(use_router):
    use_router("audio_agent")
    command = graph.supervisor_node({"user_request": "q", "audio_path": "a.mp3", "results": {}})
    assert command.goto == "audio_agent"
    assert command.update == {"task": "task for audio_agent", "steps": 1}


def test_router_sees_dated_prompt_and_status(use_router):
    router = use_router("writer")
    state = {"user_request": "q", "results": {}}
    graph.supervisor_node(state)
    system, human = router.messages[0]
    assert f"Today's date is {date.today()}." in system.content
    assert human.content == graph.status(state)


def test_agent_that_already_ran_goes_to_writer(use_router):
    use_router("vision_agent")
    state = {"user_request": "q", "image_path": "i.jpg", "results": {"vision_agent": "red"}}
    assert graph.supervisor_node(state).goto == "writer"


def test_agent_without_its_file_goes_to_writer(use_router):
    use_router("audio_agent")
    assert graph.supervisor_node({"user_request": "q", "results": {}}).goto == "writer"


def test_step_limit_skips_the_router(use_router):
    router = use_router()
    command = graph.supervisor_node({"user_request": "q", "steps": graph.MAX_STEPS, "results": {}})
    assert command.goto == "writer"
    assert router.messages == []


def fake_node(name: str, calls: list):
    def node(state):
        calls.append((name, state["task"]))
        return {"results": {name: f"{name} done"}}

    return node


def test_graph_runs_agents_then_writer_and_keeps_every_result(monkeypatch, use_router):
    use_router("audio_agent", "research_agent", "writer")
    calls = []
    monkeypatch.setattr(graph, "audio_node", fake_node("audio_agent", calls))
    monkeypatch.setattr(graph, "research_node", fake_node("research_agent", calls))
    monkeypatch.setattr(graph, "writer_node", lambda state: {"final_report": str(sorted(state["results"]))})

    result = graph.build_graph().invoke({"user_request": "q", "audio_path": "a.mp3"})

    assert calls == [("audio_agent", "task for audio_agent"), ("research_agent", "task for research_agent")]
    assert result["final_report"] == "['audio_agent', 'research_agent']"


def test_graph_shape():
    drawn = graph.build_graph().get_graph()
    edges = {(e.source, e.target) for e in drawn.edges}
    assert ("__start__", "supervisor") in edges
    assert ("writer", "__end__") in edges
    for agent in graph.AGENTS:
        assert ("supervisor", agent) in edges
        assert (agent, "supervisor") in edges