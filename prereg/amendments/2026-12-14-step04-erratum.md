# Amendment 2026-12-14: erratum to the step 04 amendment

Committed by Ryu Kakuta on 2026-12-14, after the step 04 amendment and before STOP K.

1. Section 4 says the id of the one row that matches a short template is in `template_scan_ids.csv`. The scan did not write it there. The row is `6dd9929bebf5ac7424c11926483ba884cdea7a2099d2caac52bb471f22ab1112`, in train. No fit or count changes.
2. Section 4's "after the freeze" means after the probe is frozen at STOP K, not after `prereg/freeze.json`. The matched rows are train and tune rows, so their logits are reported at STOP K.