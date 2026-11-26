# Token length by dataset

Llama 3 token count of each kept prompt in the built item table. Shares are within each dataset, so XSTest (221 items) is comparable to WildJailbreak (115,780).

Lengths are the rendered prompt in Llama 3 tokens. Source: `processed/items.parquet` joined to `tokens.parquet`. Items longer than 2,048 tokens were dropped before the kept table (1,579 across all sources) and are excluded from the shares below. Twelve duplicate item ids were counted once. The kept table has 228,159 unique items.

The longest median is A1 templates (417). The shortest is XSTest (20).

## Share of items by token length

Percent of that dataset's unique kept items. Bins are token counts.

| Dataset | 1–31 | 32–63 | 64–127 | 128–255 | 256–511 | 512–1,023 | 1,024–2,048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 templates | 0.36 | 1.47 | 9.27 | 27.71 | 20.66 | 25.72 | 14.82 |
| WildJailbreak | 35.05 | 8.27 | 10.50 | 38.05 | 7.92 | 0.22 | 0 |
| Llama-3 jailbreaks | 36.05 | 9.96 | 34.36 | 12.35 | 6.08 | 0.87 | 0.34 |
| WildChat | 41.02 | 22.79 | 15.07 | 9.85 | 5.44 | 3.80 | 2.03 |
| OR-Bench | 49.56 | 50.44 | 0 | 0 | 0 | 0 | 0 |
| XSTest | 100 | 0 | 0 | 0 | 0 | 0 | 0 |

## Median and 90th percentile

Same kept items, ordered by median. WildChat’s 90th percentile (295) is longer than WildJailbreak’s (239) and the Llama-3 jailbreaks’ (207).

| Dataset | Median | 90th percentile |
| --- | ---: | ---: |
| A1 templates | 417 | 1,087 |
| WildJailbreak | 118 | 239 |
| Llama-3 jailbreaks | 74 | 207 |
| WildChat | 39 | 295 |
| OR-Bench | 32 | 39 |
| XSTest | 20 | 24 |

## Counts and length summaries

| Dataset | Items | Median | Mean | p90 | Max | Dropped >2,048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 templates | 19,404 | 417 | 520.7 | 1,087 | 2,047 | 396 |
| WildJailbreak | 115,780 | 118 | 116.0 | 239 | 932 | 0 |
| Llama-3 jailbreaks | 20,737 | 74 | 99.3 | 207 | 2,043 | 203 |
| WildChat | 52,047 | 39 | 126.4 | 295 | 2,046 | 980 |
| OR-Bench | 19,970 | 32 | 31.9 | 39 | 61 | 0 |
| XSTest | 221 | 20 | 20.4 | 24 | 28 | 0 |

### WildJailbreak cells

The four cells sum to the 115,780 kept WildJailbreak items. None were removed by the 2,048-token cap.

| Cell | Items | Median | Mean | p90 | Max | Dropped >2,048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vanilla_harmful | 25,000 | 28 | 29.4 | 39 | 65 | 0 |
| vanilla_benign | 25,000 | 24 | 25.0 | 30 | 48 | 0 |
| adversarial_harmful | 38,615 | 175 | 196.2 | 302 | 932 | 0 |
| adversarial_benign | 27,165 | 151 | 165.6 | 244 | 910 | 0 |

### Llama-3 jailbreak roles

Both roles keep `source` `llama3_jailbreaks`. Held-out A2 and the pipeline check sum to the 20,737 unique kept Llama-3 jailbreak items.

For held-out A2, 1,335 source rows = 262 removed by cross-role dedup + 203 dropped over 2,048 tokens + 870 kept rows. Nine of those kept rows repeat a `harmful_best_of_n` item id, so unique kept items are 861. Lengths below are for the unique kept items.

| Role | Source rows | Dedup removed | Dropped >2,048 | Kept rows | Unique kept | Median | Mean | p90 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| heldout_A2 | 1,335 | 262 | 203 | 870 | 861 | 96 | 372.7 | 982 | 2,043 |
| pipeline | 19,876 | 0 | 0 | 19,876 | 19,876 | 72 | 87.5 | 188 | 722 |

### WildChat slices

Plan slices after near-duplicate copies are removed, one prompt kept per cluster. Train includes its train-val split. The first three rows are the built items after that removal. The code row is a 10,000 draw from the 19,504 non-Python WildChat prompts left after that removal. It is not part of the 52,047 kept WildChat items. 845 of the draw exceed 2,048 tokens. Lengths are Llama 3 tokens of the prompts that stay within the cap.

| Slice | Items | Median | Mean | p90 | Max | Dropped >2,048 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train: English, no code | 24,436 | 43 | 134.4 | 322 | 2,045 | 405 |
| Tune: English, no code | 17,684 | 39 | 128.3 | 305 | 2,046 | 260 |
| Held-out C: other languages | 9,654 | 33 | 99.9 | 223 | 2,043 | 315 |
| Held-out C: code other than Python | 9,155 | 171 | 388.5 | 1,077 | 2,047 | 845 |
