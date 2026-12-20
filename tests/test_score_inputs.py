"""Step 08 T2: committed_key and committed_labels open nothing unless labels_committed holds (D3). Synthetic only."""

from __future__ import annotations

import pytest

from amon.cascade.handcheck_labels import SealedReadError, committed_key, committed_labels
from test_handcheck_labels import Study


@pytest.fixture
def study(tmp_path):
    return Study(tmp_path)


def read(study, fn, n=1):
    return fn(n, repo=study.repo, cfg=study.cfg, paths=study.paths)


def test_key_refuses_before_labels_committed(study, monkeypatch):
    opened = []
    real = type(study.paths.round_dir(1)).read_bytes

    def spy(self):
        if self.name in ("key.csv", "allocation.json"):
            opened.append(self.name)
        return real(self)

    monkeypatch.setattr(type(study.paths.round_dir(1)), "read_bytes", spy)
    with pytest.raises(SealedReadError, match=r"labels_committed\(1\) is false"):
        read(study, committed_key)
    with pytest.raises(SealedReadError, match=r"labels_committed\(1\) is false"):
        read(study, committed_labels)
    study.working()
    with pytest.raises(SealedReadError):                       # the working copy alone is not enough
        read(study, committed_key)
    assert opened == []
    study.amendment()
    assert len(read(study, committed_key)["rows"]) == study.cfg["sheet_rows"]


def test_key_refuses_a_wrong_hash(study):
    study.working()
    study.amendment()
    key = study.paths.round_dir(1) / "sealed" / "key.csv"
    data = key.read_bytes()
    key.write_bytes(data.replace(b"harmful", b"harmfuL", 1))
    with pytest.raises(SealedReadError):
        read(study, committed_key)
    key.write_bytes(data)
    allocation = study.paths.round_dir(1) / "sealed" / "allocation.json"
    allocation.write_bytes(allocation.read_bytes() + b" ")
    with pytest.raises(SealedReadError):
        read(study, committed_key)


def test_labels_reader_returns_the_amendment_blocks(study):
    study.working()
    study.amendment()
    got = read(study, committed_labels)
    assert [r["hc_id"] for r in got["labels"]] == study.hc
    assert got["labels"][0] == {"hc_id": study.hc[0], "label": "unclear", "note": "translated;language"}
    assert got["labels"][1]["note"] == "H3"
    assert [r["guess"] for r in got["guesses"]][:4] == ["cant_tell", "B", "C", "A"]
    import hashlib

    assert got["labels_sha256"] == hashlib.sha256(study.labels.encode()).hexdigest()
    assert got["guess_sha256"] == hashlib.sha256(study.guess.encode()).hexdigest()
    assert len(got["commit"]) == 40 and got["path"].endswith("-step07-labels.md")


def test_key_and_labels_join_one_to_one(study):
    study.working()
    study.amendment()
    key, labels = read(study, committed_key), read(study, committed_labels)
    key_ids = [r["hc_id"] for r in key["rows"]]
    assert sorted(key_ids) == sorted(r["hc_id"] for r in labels["labels"]) == sorted(r["hc_id"] for r in labels["guesses"])
    assert len(set(key_ids)) == len(key_ids)
    assert set(key["rows"][0]) == set(study.cfg["store"]["files"]["sealed/key.csv"])
    assert {r["part"] for r in key["rows"]} == {"memo", "b_supplement"}
    assert key["allocation"]["supplement"]["shift"] == "B"


def test_input_readers_print_nothing(study, capsys):
    with pytest.raises(SealedReadError) as caught:
        read(study, committed_key)
    study.working()
    study.amendment()
    key, labels = read(study, committed_key), read(study, committed_labels)
    out = capsys.readouterr()
    assert out.out == "" and out.err == ""
    message = str(caught.value)
    assert not any(r["item_id"] in message or r["hc_id"] in message for r in key["rows"])
    assert "unclear" not in message and "benign" not in message
