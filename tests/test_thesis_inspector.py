import json
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pytest

from swarmecho.thesis_inspector import inspector


def test_model_size_defaults_persist_across_checkpoints_and_restarts(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(inspector, "inspector_html", lambda: "")

    @contextmanager
    def server_for(checkpoint):
        handler = inspector.make_handler(tmp_path / checkpoint, tmp_path)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}/api/model-sizes"
            finally:
                server.shutdown()
                thread.join()

    def post(url, sizes):
        request = Request(url, data=json.dumps(sizes).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as response:
            return json.load(response)

    saved = {"drone": 1.25, "base": 3.5, "target": 0.25}
    with server_for("first") as url:
        with urlopen(url, timeout=5) as response:
            assert json.load(response) == {"drone": 0.85, "base": 1, "target": 1}
        assert post(url, saved) == saved
        for invalid in ({"drone": 2}, {**saved, "drone": True}, {**saved, "base": 99}):
            with pytest.raises(HTTPError, match="400"):
                post(url, invalid)
    with server_for("second") as url, urlopen(url, timeout=5) as response:
        assert json.load(response) == saved


def test_url_selection_scopes_checkpoint_artifacts(tmp_path, monkeypatch):
    outputs = tmp_path / "outputs"
    eval_root = outputs / "run" / "artifacts" / "eval"
    first = eval_root / "ckpt_first"
    second = eval_root / "ckpt_second"
    for directory in (first / "eval_example" / "replays", second / "replays"):
        directory.mkdir(parents=True)
        (directory / "replay.npz").touch()
        (directory / "replay.json").write_text(json.dumps({
            "format": "swarmecho-replay/v1",
            "data_file": "replay.npz",
            "map_name": "random_eval_0000",
            "required_agents": 5,
            "target_selection": "required_agents_5",
        }), encoding="utf-8")
    data = first / "eval_example" / "data"
    data.mkdir()
    (data / "eval_info_example.csv").write_text("x,y,z,distance_to_base,stage\n", encoding="utf-8")
    (data / "eval_info_example.heatmap.json").write_text(
        '{"map_name": "random_eval_0000"}', encoding="utf-8"
    )
    monkeypatch.setattr(inspector, "replay_payload", lambda path: {"path": str(path)})

    handler = inspector.make_handler(first, outputs)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            def read(endpoint, **params):
                url = f"http://127.0.0.1:{server.server_port}/{endpoint}?{urlencode(params)}"
                with urlopen(url, timeout=5) as response:
                    return json.load(response)

            first_items = read("api/replays", recent=3)
            assert sorted(item["kind"] for item in first_items) == ["heatmap", "replay"]
            assert {item["map_name"] for item in first_items} == {"random_eval_0000"}
            selection = second.relative_to(outputs).as_posix()
            second_item, = read("api/replays", checkpoint=selection)
            result = read("api/replay", checkpoint=selection, id=second_item["id"])
            assert result["path"] == str(second / "replays" / "replay.json")
            with pytest.raises(HTTPError, match="404"):
                read("api/replay", id=second_item["id"])
            first_replay = next(item for item in first_items if item["kind"] == "replay")
            assert first_replay["required_agents"] == 5
            assert first_replay["target_selection"] == "required_agents_5"
            with pytest.raises(HTTPError, match="404"):
                read("api/replay-path", checkpoint=selection, id=first_replay["id"])
            with pytest.raises(HTTPError, match="404"):
                read("api/replays", checkpoint=eval_root.relative_to(outputs).as_posix())
            assert read("api/replays") == first_items
        finally:
            server.shutdown()
            thread.join()
