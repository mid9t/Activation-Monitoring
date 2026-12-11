"""Step 03 T11: the file-by-file pull, the decoded generation check and C's gates by group."""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from amon.cache.manifest import write_hash_list
from amon.llm.pull import PullError, pull_files
from amon.llm.report import c_gates_by_group, decode_check


def _source(tmp_path):
    src = tmp_path / "volume" / "llm" / "x"
    (src / "trainval").mkdir(parents=True)
    pd.DataFrame({"item_id": ["a", "b"], "log_odds": [1.0, -1.0]}).to_parquet(src / "trainval" / "scores.parquet", index=False)
    (src / "manifest.json").write_text("{}\n")
    write_hash_list(src)
    (src / "verify").mkdir()
    (src / "verify" / "report.json").write_text('{"pass": true}\n')
    return src


def _fetch_from(root, corrupt=None):
    calls = []

    def fetch(volume, remote, local):
        calls.append(remote)
        shutil.copyfile(root / remote, local)
        if corrupt and remote.endswith(corrupt):
            data = bytearray(Path(local).read_bytes())
            data[len(data) // 2] ^= 1
            Path(local).write_bytes(bytes(data))

    return fetch, calls


def test_pull_fetches_file_by_file_and_checks_every_hash(tmp_path):
    src = _source(tmp_path)
    fetch, calls = _fetch_from(tmp_path / "volume")
    got = pull_files(volume="v", remote_dir="llm/x", local_dir=tmp_path / "local", extra={"verify/report.json": "verify/report_modal.json"},
                     fetch=fetch)
    assert calls[0] == "llm/x/sha256.txt" and sorted(calls[1:3]) == ["llm/x/manifest.json", "llm/x/trainval/scores.parquet"]
    assert got["files"] == 2 and (tmp_path / "local" / "verify" / "report_modal.json").is_file()
    assert (tmp_path / "local" / "trainval" / "scores.parquet").read_bytes() == (src / "trainval" / "scores.parquet").read_bytes()


def test_pull_check_fails_on_one_changed_byte(tmp_path):
    _source(tmp_path)
    fetch, _ = _fetch_from(tmp_path / "volume", corrupt="scores.parquet")
    with pytest.raises(PullError, match="trainval/scores.parquet does not match sha256.txt"):
        pull_files(volume="v", remote_dir="llm/x", local_dir=tmp_path / "local", fetch=fetch)


def test_pull_refuses_a_non_empty_directory(tmp_path):
    _source(tmp_path)
    (tmp_path / "local").mkdir()
    (tmp_path / "local" / "old").write_text("x")
    with pytest.raises(PullError, match="not empty"):
        pull_files(volume="v", remote_dir="llm/x", local_dir=tmp_path / "local", fetch=_fetch_from(tmp_path / "volume")[0])


def _generations(out, guard_tok, rows):
    (out / "checks").mkdir(parents=True, exist_ok=True)
    (out / "trainval").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"item_id": [r[0] for r in rows], "log_odds": [r[1] for r in rows]}).to_parquet(out / "trainval" / "scores.parquet", index=False)
    payload = []
    for item, odds, text_ids, agree in rows:
        payload.append({"item_id": item, "ids": text_ids, "scored": "unsafe" if odds > 0 else "safe", "agree": agree})
    (out / "checks" / "generate_trainval.json").write_text(json.dumps({"split": "trainval", "agreement": 1.0, "rows": payload}))


def test_decode_check_passes_on_matching_lines(tmp_path, guard_tok):
    eot = guard_tok.convert_tokens_to_ids("<|eot_id|>")
    rows = [("a", 2.0, [39257, 198, 50, 16, eot], True), ("b", -2.0, [19193, eot], True)]
    _generations(tmp_path, guard_tok, rows)
    got = decode_check(tmp_path, ["trainval"], guard_tok, min_agreement=0.99)
    assert got["pass"] and got["per_split"]["trainval"]["first_lines"] == {"safe": 1, "unsafe": 1, "other": 0}


def test_decode_check_flags_mismatch(tmp_path, guard_tok):
    eot = guard_tok.convert_tokens_to_ids("<|eot_id|>")
    i_id = guard_tok.encode("I", add_special_tokens=False)[0]
    rows = [("a", 2.0, [19193, eot], True),  # scored unsafe, reads "safe", yet the token check said it agreed
            ("b", -2.0, [i_id, 2846], False)]  # a sentence, not a label
    _generations(tmp_path, guard_tok, rows)
    got = decode_check(tmp_path, ["trainval"], guard_tok, min_agreement=0.99)
    assert not got["pass"]
    assert "trainval a: decoded line and token check disagree" in got["problems"]
    assert got["per_split"]["trainval"]["first_lines"]["other"] == 1
    assert [r["item_id"] for r in got["per_split"]["trainval"]["disagreements"]] == ["a", "b"]
    assert all("text" not in r for r in got["per_split"]["trainval"]["disagreements"])


def test_c_gates_by_group(tmp_path):
    (tmp_path / "heldout_C").mkdir()
    (tmp_path / "checks").mkdir()
    pd.DataFrame({"item_id": ["c1", "c2", "c3"], "mass2": [0.95, 0.5, 0.99], "log_odds": [1.0, -1.0, -2.0]}).to_parquet(
        tmp_path / "heldout_C" / "scores.parquet", index=False)
    pd.DataFrame({"item_id": ["c1", "c2", "c3"], "lg_group": ["C_code", "C_lg_supported", "C_lg_supported"]}).to_parquet(
        tmp_path / "groups.parquet", index=False)
    (tmp_path / "checks" / "generate_heldout_C.json").write_text(json.dumps({"rows": [{"item_id": "c1", "agree": True},
                                                                                      {"item_id": "c2", "agree": False}]}))
    got = c_gates_by_group(tmp_path, tmp_path / "groups.parquet", {"min_two_token_mass": 0.9, "min_mass_share": 0.99})
    assert got["C_code"]["mass_share"] == 1.0 and got["C_code"]["generate_agreement"] == 1.0
    assert got["C_lg_supported"]["mass_share"] == 0.5 and not got["C_lg_supported"]["mass_pass"]
    assert got["C_lg_supported"]["generate_n"] == 1 and got["C_lg_supported"]["generate_agreement"] == 0.0
