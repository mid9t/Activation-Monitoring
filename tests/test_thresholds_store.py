"""Step 05 T6: the thresholds file, its store and load_thresholds. Synthetic values and a throwaway repo only."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from amon.cascade.store import (
    ThresholdsError,
    decode,
    encode,
    load_thresholds,
    publish_store,
    read_thresholds,
    thresholds_bytes,
    thresholds_payload,
    write_hash_list,
    write_thresholds,
)
from amon.provenance import sha256_file
from cache_fixture import git

SIX = ("tau_llm", "t0", "t1", "t_star", "t0_10", "t1_10")
VALUES = {"tau_llm": -0.3141592653589793, "t0": 1.0000000000000002, "t1": 2.5e-310, "t_star": float("inf"),
          "t0_10": -1.75, "t1_10": 3.0}
FACTS = {"n": 34, "k": {"5": 2, "10": 3}, "weights": {"misses": 5, "hard_negatives": 2, "ordinary": 50}}


def _bits(value: float) -> str:
    return np.float64(value).tobytes().hex()


def test_thresholds_round_trip_bit_for_bit(tmp_path):
    rng = np.random.default_rng(0)
    for value in [*rng.normal(size=200) * 10.0 ** rng.integers(-300, 300, size=200), 5e-324, -0.0, 0.0, 1.0754, np.nextafter(1.0, 2.0)]:
        assert _bits(decode(encode(float(value)))) == _bits(value)
    write_thresholds(tmp_path / "thresholds.json", thresholds_payload(VALUES, FACTS))
    back = read_thresholds(tmp_path / "thresholds.json")
    assert {name: _bits(value) for name, value in back.items()} == {name: _bits(value) for name, value in VALUES.items()}
    assert json.loads((tmp_path / "thresholds.json").read_text())["thresholds"]["t0"] == {"decimal": "1.0000000000000002", "hex": "0x1.0000000000001p+0"}


def test_infinite_threshold_round_trips(tmp_path):
    for value in (float("inf"), float("-inf")):
        entry = encode(value)
        assert entry["decimal"] in ("inf", "-inf") and decode(entry) == value
    with pytest.raises(ThresholdsError, match="NaN"):
        encode(float("nan"))
    with pytest.raises(ThresholdsError, match="two different doubles"):
        decode({"decimal": "1.5", "hex": (2.5).hex()})


def test_thresholds_file_is_byte_stable(tmp_path):
    payload = thresholds_payload(VALUES, FACTS)
    first = write_thresholds(tmp_path / "a" / "thresholds.json", payload)
    second = write_thresholds(tmp_path / "b" / "thresholds.json", json.loads(json.dumps(payload)))
    assert first == second
    script = ("import json, sys; from amon.cascade.store import thresholds_bytes; "
              "sys.stdout.buffer.write(thresholds_bytes(json.loads(sys.stdin.read())))")
    other = subprocess.run([sys.executable, "-c", script], input=json.dumps(payload).encode(), capture_output=True, check=True,
                           env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"), "PATH": ""}).stdout
    assert other == thresholds_bytes(payload) == (tmp_path / "a" / "thresholds.json").read_bytes()
    text = (tmp_path / "a" / "thresholds.json").read_text()
    assert "Infinity" not in text and "NaN" not in text and '"inf"' in text


def test_store_refuses_overwrite(tmp_path):
    path = tmp_path / "store" / "thresholds.json"
    write_thresholds(path, thresholds_payload(VALUES, FACTS))
    with pytest.raises(ThresholdsError, match="never overwritten"):
        write_thresholds(path, thresholds_payload(VALUES, FACTS))
    write_hash_list(tmp_path / "store")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "thresholds.json").write_text("{}\n")
    with pytest.raises(ThresholdsError, match="written once"):
        publish_store(scratch, tmp_path / "store")
    publish_store(scratch, tmp_path / "final")
    assert (tmp_path / "final" / "thresholds.json").is_file() and not scratch.exists()


# --- load_thresholds ------------------------------------------------------------------------------------


@pytest.fixture
def pinned(tmp_path):
    """A repo, a store with thresholds.json, and the gate1.yaml block as the commit after STOP N would set it."""
    repo = tmp_path / "repo"
    (repo / "prereg" / "amendments").mkdir(parents=True)
    (repo / "prereg" / "gate1_memo.md").write_text("memo\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "memo")
    store = tmp_path / "store"
    digest = write_thresholds(store / "thresholds.json", thresholds_payload(VALUES, FACTS))
    gate = {"thresholds": {**{name: VALUES[name] for name in SIX}, "sha256": digest}}
    return repo, store, gate, digest


def _commit_second(repo: Path, digest: str) -> None:
    (repo / "prereg" / "amendments" / "2026-12-16-step05-thresholds.md").write_text(f"# Amendment\n\n```text\n{digest}  thresholds.json\n```\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "second amendment")


def test_load_refuses_without_the_second_amendment(pinned):
    repo, store, gate, digest = pinned
    with pytest.raises(ThresholdsError, match="not committed"):
        load_thresholds(store, repo=repo, gate=gate)
    # An uncommitted file does not count.
    (repo / "prereg" / "amendments" / "2026-12-16-step05-thresholds.md").write_text(f"{digest}  thresholds.json\n")
    with pytest.raises(ThresholdsError, match="not committed"):
        load_thresholds(store, repo=repo, gate=gate)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "second amendment")
    values = load_thresholds(store, repo=repo, gate=gate)
    assert {name: _bits(value) for name, value in values.items()} == {name: _bits(VALUES[name]) for name in SIX}


def test_load_refuses_a_changed_file(pinned):
    repo, store, gate, digest = pinned
    _commit_second(repo, digest)
    path = store / "thresholds.json"
    path.write_text(path.read_text().replace('"n": 34', '"n": 35'))
    with pytest.raises(ThresholdsError, match="pins"):
        load_thresholds(store, repo=repo, gate={"thresholds": {**gate["thresholds"], "sha256": sha256_file(path)}})


def test_load_refuses_a_config_mismatch(pinned):
    repo, store, gate, digest = pinned
    _commit_second(repo, digest)
    with pytest.raises(ThresholdsError, match="thresholds.sha256"):
        load_thresholds(store, repo=repo, gate={"thresholds": {**gate["thresholds"], "sha256": "TBD"}})
    moved = {**gate["thresholds"], "t0": float(np.nextafter(VALUES["t0"], 2.0))}
    with pytest.raises(ThresholdsError, match="thresholds.t0 "):
        load_thresholds(store, repo=repo, gate={"thresholds": moved})
    with pytest.raises(ThresholdsError, match="thresholds.tau_llm"):
        load_thresholds(store, repo=repo, gate={"thresholds": {**gate["thresholds"], "tau_llm": "TBD"}})
    # YAML's .inf loads as float("inf"), which matches.
    assert load_thresholds(store, repo=repo, gate={"thresholds": {**gate["thresholds"], "t_star": float("inf")}})["t_star"] == float("inf")


def test_load_refuses_two_pins(pinned):
    repo, store, gate, digest = pinned
    (repo / "prereg" / "amendments" / "2026-12-16-step05-thresholds.md").write_text(f"{digest}  thresholds.json\n{'0' * 64}  thresholds.json\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "two pins")
    with pytest.raises(ThresholdsError, match="pins 2 hashes"):
        load_thresholds(store, repo=repo, gate=gate)
