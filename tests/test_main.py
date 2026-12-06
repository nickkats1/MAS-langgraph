import pytest

from src import main


class FakeGraph:
    def __init__(self):
        self.state = None

    def invoke(self, state):
        self.state = state
        return {"final_report": "Finished report"}


class FakeJudgment:
    def model_dump_json(self, indent):
        return '{"answers_request": true}'


@pytest.fixture
def fake_graph(monkeypatch):
    graph = FakeGraph()
    monkeypatch.setattr(main, "build_graph", lambda: graph)
    monkeypatch.setattr(main, "load_dotenv", lambda path: None)
    return graph


def test_request_without_files(fake_graph, capsys):
    main.main(["Find current news"])
    assert fake_graph.state == {"user_request": "Find current news"}
    assert capsys.readouterr().out.strip() == "[writer] final report:\nFinished report"


def test_request_with_files(fake_graph):
    main.main(["Describe these", "--audio", "clip.mp3", "--image", "dog.jpg"])
    assert fake_graph.state == {"user_request": "Describe these", "audio_path": "clip.mp3", "image_path": "dog.jpg"}


def test_judge_flag_prints_judgment(fake_graph, monkeypatch, capsys):
    monkeypatch.setattr(main, "judge_report", lambda result: FakeJudgment())
    main.main(["q", "--judge"])
    assert '{"answers_request": true}' in capsys.readouterr().out


def test_request_is_required():
    with pytest.raises(SystemExit):
        main.main([])