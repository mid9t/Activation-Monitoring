"""T12 on the fixture store: what it writes, what it refuses, and what it never says."""

import json

import numpy as np
import pytest

import amon.probe.heldout as heldout
from amon.guard import GuardError, guard_read
from amon.probe.config import probe_paths
from amon.probe.store import THREAD_VARIABLES
from amon.provenance import sha256_file
from probe_fixture import HELD_OUT, build, build_cache, build_store, verify


@pytest.fixture
def fx(tmp_path, monkeypatch):
    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    fx = build_store(build_cache(build(tmp_path)))
    chosen = json.loads((fx.store / "chosen.json").read_text())
    (fx.store / "verify").mkdir()
    (fx.store / "verify" / "report.json").write_text(json.dumps(verify(fx)))
    fx.cfg["selected"] = {"layer": chosen["layer"], "C": chosen["C"], "store": str(fx.store),
                          "weights_sha256": sha256_file(fx.store / "probe" / "weights.npz"), "scaler_sha256": sha256_file(fx.store / "probe" / "scaler.npz")}
    fx.lines = []
    return fx


def run(fx):
    return heldout.run_heldout(repo=fx.repo, paths=probe_paths(fx.cfg, fx.data), cfg=fx.cfg, weights=fx.weights, log=fx.lines.append)


def files(fx):
    return {path.name for path in (fx.store / "logits").iterdir()}


def test_heldout_run_completes_the_store(fx):
    before = {path: sha256_file(path) for path in fx.store.rglob("*.np*")}
    report = run(fx)
    assert report["scope"] == "full" and report["pass"], [c for c in report["checks"] if not c["pass"]]
    assert files(fx) == {f"{split}.npy" for split in [*fx.spec, "heldout_A2_turns"]}
    assert all(sha256_file(path) == digest for path, digest in before.items())
    manifest = json.loads((fx.store / "manifest.json").read_text())
    assert [entry["stage"] for entry in manifest["runs"]] == ["run", "heldout"]
    with pytest.raises(heldout.HeldoutError, match="never overwrites"):
        run(fx)


def test_heldout_logits_refuse_label(fx):
    run(fx)
    reads = [read for read in json.loads((fx.store / "manifest.json").read_text())["reads"] if read["split"] in HELD_OUT]
    assert {read["split"] for read in reads} == set(HELD_OUT) and {read["purpose"] for read in reads} == {"step04_logits"}
    for split in HELD_OUT:
        for column in ("label", "group", "cell", "messages"):
            with pytest.raises(GuardError):
                guard_read(split, ["item_id", column], purpose="step04_logits")


def test_heldout_report_holds_counts_only(fx):
    run(fx)
    record = json.loads((fx.store / "checks" / "heldout.json").read_text())
    for entry in record.values():
        assert all(isinstance(value, bool) or key in ("rows", "sha256") for key, value in entry.items())
    said = "\n".join(line for line in fx.lines if any(split in line for split in HELD_OUT))
    assert said and "." not in said


def test_final_reading_equals_row_logit(fx, monkeypatch):
    real = heldout.CacheReader.turn_vectors

    def moved(self, layer, split="heldout_A2"):
        matrix = np.array(real(self, layer, split))
        matrix[2] += 1
        return matrix

    monkeypatch.setattr(heldout.CacheReader, "turn_vectors", moved)
    with pytest.raises(heldout.HeldoutError, match="heldout_A2_turns: final_equals_row"):
        run(fx)
    assert files(fx) == {"train.npy", "trainval.npy", "tune.npy", "pipeline.npy"}


def test_refuses_without_selected(fx, monkeypatch):
    opened = []
    monkeypatch.setattr(heldout.CacheReader, "vectors", lambda *a: opened.append(a))
    good = dict(fx.cfg["selected"])
    for change, word in (({"layer": "TBD"}, "not set"), ({"weights_sha256": "0" * 64}, "weights_sha256"), ({"C": 0.5}, "C"), ({"store": "/elsewhere"}, "names the store")):
        fx.cfg["selected"] = {**good, **change}
        with pytest.raises(heldout.HeldoutError, match=word):
            run(fx)
    fx.cfg["selected"] = good
    np.save(fx.store / "logits" / "tune.npy", np.zeros(3))
    with pytest.raises(heldout.HeldoutError, match="does not match its sha256.txt"):
        run(fx)
    assert not opened


def test_refuses_another_machine(fx, monkeypatch):
    monkeypatch.setattr(heldout, "machine_record", lambda: {**json.loads((fx.store / "manifest.json").read_text())["machine"], "cpu": "other"})
    with pytest.raises(heldout.HeldoutError, match="machine"):
        run(fx)
