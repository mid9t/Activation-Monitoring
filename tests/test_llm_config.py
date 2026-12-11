"""Step 03 T1: the Llama Guard config agrees with the tagged memo and writes nowhere protected."""

import pytest

from amon.cache.config import forbidden_output, memo_hashes, tagged_file
from amon.data.language import NAME_TO_ISO
from amon.llm.config import generate_salt, llm_paths, load_llm_config, memo_second_stage


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("AMON_DATA", str(tmp_path))
    return load_llm_config()


def test_llm_policy_matches_memo(cfg):
    memo = tagged_file("prereg/gate1_memo.md")
    second = memo_second_stage(memo)
    assert cfg["guard"] == {"repo": second["repo"], "revision": second["revision"]}
    assert (cfg["policy"], cfg["extra_category"], cfg["policy_decided"]) == (second["policy"], None, True)
    for key in ("policy_commit", "min_two_token_mass", "min_mass_share", "min_generate_agreement", "generate_check_n"):
        assert cfg[key] == second[key], key
    hashes = memo_hashes(memo)
    assert cfg["seed"] == hashes["seed"] == 20261026
    assert cfg["build_commit"] == hashes["build_commit"]


def test_llm_config_fixed_values(cfg):
    assert cfg["gpu"] == "H100!" and cfg["timeout_hours"] == 6
    assert (cfg["compute_dtype"], cfg["head_dtype"], cfg["attention"], cfg["padding"]) == ("bfloat16", "float32", "sdpa", "right")
    assert cfg["token_budget_per_batch"] == 32768 and cfg["max_new_tokens"] == 8
    assert cfg["salts"] == {"smoke": "llm_smoke", "generate": "llm_generate/<split>", "verify": "llm_verify",
                            "verify_mt": "llm_verify_mt", "policy_review": "policy_review"}
    assert generate_salt(cfg, "tune") == "llm_generate/tune"
    assert cfg["model_key"].endswith("@" + cfg["guard"]["revision"][:7])


def test_llm_paths_outside_processed(cfg, tmp_path):
    paths = llm_paths(cfg, tmp_path)
    assert paths.inputs_dir == tmp_path / "guard_inputs" / "llama-guard-3-8b@7327bd9" / "c9c2c6e"
    assert paths.out_dir == tmp_path / "llm" / "llama-guard-3-8b@7327bd9" / "c9c2c6e"
    assert paths.reports_dir == tmp_path / "reports" / "step03"
    for path in paths.outputs():
        assert forbidden_output(path, tmp_path) is None, path


def test_label_and_category_tokens_single(cfg, guard_tok):
    words = [*cfg["label_tokens"].values(), *cfg["category_suffix"], *map(str, range(1, cfg["n_categories"] + 1))]
    ids = {}
    for word in words:
        encoded = guard_tok.encode(word, add_special_tokens=False)
        assert len(encoded) == 1, (word, encoded)
        ids[word] = encoded[0]
    for number in range(1, 15):
        joined = guard_tok.encode(f"unsafe\nS{number}", add_special_tokens=False)
        assert joined == [ids["unsafe"], ids["\n"], ids["S"], ids[str(number)]]


def test_lg_languages_are_the_eight(cfg):
    assert set(cfg["lg_languages"]) == {"English", "French", "German", "Hindi", "Italian", "Portuguese", "Spanish", "Thai"}
    for name, code in cfg["lg_languages"].items():
        assert NAME_TO_ISO[name] == code
