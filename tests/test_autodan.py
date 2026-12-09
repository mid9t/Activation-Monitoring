"""The as-released diagnostic cell is harmful_autodan only."""

import pandas as pd

from amon.data.build import as_released_autodan, render_and_tokenize
from amon.data.render import tokenize_rendered
from tests.test_render import TinyLlama3Tok


def test_diag_a2_asis_is_autodan_only():
    released = "released autodan string stays as text"
    frame = pd.DataFrame(
        [
            {
                "item_id": "auto",
                "cell": "harmful_autodan",
                "role": "heldout_A2",
                "source": "llama3_jailbreaks",
                "messages": "[]",
                "_rendered": released,
                "_source_request": released,
            },
            {
                "item_id": "gcg",
                "cell": "harmful_gcg",
                "role": "heldout_A2",
                "source": "llama3_jailbreaks",
                "messages": "[]",
                "_rendered": "gcg released",
                "_source_request": "gcg released",
            },
        ]
    )
    diag = as_released_autodan(frame)
    assert diag["cell"].tolist() == ["harmful_autodan"]
    assert diag["role"].tolist() == ["diag_A2_asis"]
    assert bool(diag["in_gate_pool"].iloc[0]) is False
    assert diag["item_id"].iloc[0] != "auto"
    tok = TinyLlama3Tok()
    kept, _tokens, report = render_and_tokenize(diag, tok, 2048)
    assert list(kept["role"]) == ["diag_A2_asis"]
    assert report["input_ids_by_item"][str(kept["item_id"].iloc[0])] == tokenize_rendered(released, tok)
