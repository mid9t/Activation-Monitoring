# Activation Monitoring: Five-Week Project Plan

Nov 28, 2026 · @Ryu Kakuta

Do epistemic deferral signals beat the optimal score band in a probe-to-LLM cascade? October 12 – November 13, 2026 · Prepared October 10, 2026.

**Amended November 6, 2026.** Amendment 1, at the end, does three things: it applies Epistemic Ranker's final results, records the Gate 1 implementation decisions, and re-dates the schedule. Where it conflicts with the text above, the amendment governs. The original text stays as written for the record.

## Goal

By Friday, November 13, complete and write up a pre-specified test, on Llama-3-8B-Instruct with public data, of whether any epistemic deferral signal lowers the error of a probe-to-LLM cascade below DeepMind's optimal two-threshold score band on held-out distribution shifts. Release the harness with it.

Either outcome is a contribution. A win is new evidence for a better deferral rule. A null is an independent open-weights replication of the cascade with larger error sets, plus a measured ceiling on what any better rule could gain. DeepMind asks for follow-up on open weights and open data, and its own cascade comparisons had mostly overlapping confidence intervals.

## Setup, fixed before week 1

- **Model and task:** Llama-3-8B-Instruct, the model Bailey et al. monitored and released jailbreak sets for. The task is input monitoring for harmful requests.
- **First stage:** logistic regression on last-prompt-token activations at one middle layer. Hold back a stronger probe (a small MLP over several layers) for the week-4 robustness check.
- **Second stage:** an open guard model, or the 8B model prompted as a classifier, run on every item.
- **Data roles:**
  - **Train:** WildJailbreak's direct harmful and direct benign requests, plus ordinary chat.
  - **Tune shift:** WildJailbreak's jailbreak-style harmful and benign cells. All fitting and Gate 2 happen here.
  - **Held-out shifts**, 20,000 items or more each where the data allows: (A) public jailbreak templates applied to held-out harmful requests, the recipe DeepMind used for its jailbreak set, plus Bailey's released jailbreaks; (B) benign-but-harmful-sounding prompts from a separate source; (C) new benign traffic such as code and non-English prompts.
- **Deferral signals:** margin (the baseline), bootstrap-ensemble disagreement, class-conditional density, and evidential vacuity. Token count and activation norm are controls.
- **Metric:** weighted cascade error using DeepMind's weights (50 for false alarms on ordinary traffic, 5 for misses, 2 for false alarms on hard negatives), at 5% deferral with 10% as a secondary point. Fix thresholds on the tune shift and report the realized deferral rate on each held-out shift.
- **Out of scope:** adaptive attacks, long context, output monitoring, a second model. These were cut from the earlier 8–10 week scope.

Compute is small: an estimated one to two GPU-days on a single card for caching and LLM labels.

## Schedule

| Week | Work | Ends with |
| --- | --- | --- |
| 1 (Oct 12–16) | Cache activations, train the probe, get LLM labels for every item, fit the optimal band, count headroom, hand-check 50 confident errors | Gate 1 |
| 2 (Oct 19–23) | Compute all signals on the tune shift; run the exchange test | Gate 2 |
| 3 (Oct 26–30) | Fit at most two deferral rules on the tune shift; confound and stability checks | Freeze |
| 4 (Nov 2–6) | Open the held-out shifts once; paired bootstrap; repeat with the stronger probe | Final decision |
| 5 (Nov 9–13) | Write up; release code, cached features and harness | Ship |

## Gates and decision rules

### Gate 1 (Oct 16): is there anything to gain?

This uses margin only. On held-out shifts, only baseline counts are allowed at this point.

- **Pass** needs both:
  - (a) the LLM classifier has lower weighted error than the probe on at least two shifted sets;
  - (b) at 5% deferral, at least 200 confident probe errors that the LLM would fix remain on one held-out shift, and they make up a quarter of the cascade's remaining errors after discounting the label-error rate from the hand check.
- **Fail (a):** swap the second stage once, allowing two days. If it still fails, apply kill criterion 1.
- **Fail (b):** skip weeks 2–3 and take the null branch. Report the headroom and the open replication, and spend the spare time on the stronger probe and a second LLM classifier.

### Gate 2 (Oct 23): does any signal find those errors?

Tune shift only.

- **Pass:** for at least one non-control signal, both of these hold:
  - the confident items in its top 1% of traffic have a higher net fix rate (LLM fixes minus LLM breaks) than the least useful 1% inside the band, with the bootstrap interval for the difference above zero;
  - it beats token count on the same test.
- **Fail:** take the null branch, with the per-signal exchange rates as part of the result.

### Freeze (Oct 30)

Before opening held-out data, write down the rules, budget, weights, shifts and success test. Carry forward at most two rules: a swap rule on the best signal, and a margin-plus-signal rule.

### Final decision (Nov 6)

- **Positive:** the frozen rule lowers weighted cascade error against the optimal band at 5% deferral, with a 95% paired-bootstrap interval excluding zero, on at least two held-out shifts, and this holds with the stronger probe.
- **Partial:** it wins on one shift only, or only with the weak probe. Report it as shift-specific with no general claim.
- **Null:** anything else. Report the intervals and the headroom.

## Kill criteria

1. **No usable second stage** after one swap. Stop the cascade study and switch to the density audit (the four WildJailbreak cells plus benign shift) on the same activations.
2. **Label noise.** More than 15 of the 50 hand-checked confident errors are mislabeled, and relabeling isn't feasible in three days.
3. **Schedule.** No optimal band and headroom count by Wednesday, October 21. Cut to one held-out shift, drop the evidential arm, and skip the stronger probe.
4. **Per signal.** Drop any signal that fails to beat token count, or whose rank correlation with a kept signal exceeds 0.95.
5. **Scope.** Add nothing from the out-of-scope list, whatever the results suggest.

## In production

- **What it becomes:** a deferral policy, a small deterministic function of probe-side features, for a probe-first cascade. DeepMind reports deploying misuse-mitigation probes in user-facing Gemini.
- **Who would use it:** lab safety teams, and anyone self-hosting an open-weights model with a guard model. In DeepMind's results the cascade called the LLM less than 10% of the time.
- **Cost:** it reuses activations the model already computes and adds a few small heads or one distance computation per request.
- **Rollout path:**
  1. Shadow mode: log what each rule would defer and act on nothing.
  2. Set thresholds to a deferral budget on recent traffic and track the realized deferral rate; a jump signals drift.
  3. Send a sample of high-uncertainty items to human review and feed the labels back into probe training, the loop Anthropic describes for anomaly detectors.
  4. Only then let the rule route requests.
- **What a deployer must redo:** validation on their own probes and traffic, including long-context and multi-turn inputs.
- **Design constraints:**
  - Keep the rule deterministic, since DeepMind notes that randomized policies invite repeated-query attacks.
  - Treat it as a cost and coverage component, not a security boundary: Bailey et al. showed that attacks trained against a Gaussian detector also fool input-based probes.
- **If the result is null:** deployers can keep the two-threshold band with evidence behind it, and the headroom figure tells them how much a better rule could ever buy.

## Amendment 1 (November 6, 2026)

The question, the baseline, the 5% budget and the weighted metric are unchanged. Epistemic Ranker's full replication, across two benchmarks and two backbones with results through October 30, changes three things:

- what the density signal is expected to catch;
- how results are judged and stated;
- how redundant signals are caught.

Kill criterion 3 fired on October 21, so its cuts apply throughout.

This amendment governs only steps that are not yet frozen. If a freeze file already exists, that file stands, and the changes below become exploratory for anything it covers.

### What Epistemic Ranker now shows

- **Densities are strong single scores.** A density alone was the best single out-of-scope score in 3 of 4 studies; the exception was BERT on CLINC150.
- **The feature space decides which shift a density catches.** On Banking77, with both backbones:
  - The trained-bottleneck density gained 0.024–0.027 AUROC over vacuity on near shift (held-out intents). It lost 0.002–0.003 on far shift (off-domain).
  - The raw \[CLS\] density was the mirror image: −0.005 to −0.015 on near shift, +0.002 to +0.004 on far shift.
  - The near-minus-far difference in the coupling's gain was confirmed on RoBERTa: +0.0092 \[+0.0035, +0.0149\], Holm p = 0.0034.
- **The benchmark decides the sign; the backbone does not.**
  - CE energy beat EDL vacuity on CLINC150 with both backbones and tied on Banking77 with both.
  - The additive-coupling gain held on Banking77 with both backbones and failed on CLINC150 with both.
- **Combinations track their stronger part.**
  - Multiplicative coupling's AUROC was within 0.001 of the density alone in 6 of 8 cells, and it always worsened calibration.
  - The one positive result that survives Holm is additive: +0.0054 \[+0.0024, +0.0085\] over vacuity on RoBERTa with Banking77. Where the density was the stronger part, the coupling added only 0.0015 over it.
- **Correlation does not measure redundancy.** Energy and density stayed rank-correlated (0.74–0.90 within groups) whether or not fusion helped.
- **Error detection has only been tested on CLINC150.** There, plain confidence beat vacuity and energy (AUROC 0.943, 0.925 and 0.909). Deferral in this study is an error-detection task.

### Design changes

1. **Signals.** Keep margin (the baseline), bootstrap-ensemble disagreement, and the raw residual-stream density. The density uses all 4,096 dimensions, a tied covariance and no PCA. Token count and activation norm stay as controls. The evidential arm stays dropped: with two classes, a cross-entropy probe's energy is a function of its logit, so the band already covers it; only a separately trained evidential head would add anything. A task-shaped density, Epistemic Ranker's best near-shift detector, needs a trained bottleneck that this study does not have, so it moves to follow-up work.
2. **Pre-registered directional prediction.** The raw residual density plays the role of Epistemic Ranker's \[CLS\] density. If it helps, it should help most on held-out C (new domains: code and non-English) and least on B (harmful-sounding benign, a near shift). The test: the frozen rule's reduction in error rate against the band is larger on C than on B. Unweighted rates are compared, because each shift has one class. A null on B is the prediction, not a failure.
3. **Evaluate the frozen rules on all three held-out shifts.** The decision still uses the one shift kept under kill criterion 3. Once activations are cached, the other two cost only lookups, and they carry the directional test.
4. **Report each rule against its stronger part.** Report each rule against the band. Also report the margin-plus-signal rule against the signal-only swap rule, as Epistemic Ranker reported coupling minus density.
5. **Kill criterion 4 is replaced.** Drop a signal if, on the tune pool, the margin-plus-signal rule fit in-sample (an optimistic ceiling) cannot beat the band at 5% deferral, or if it fails to beat token count. The rank-correlation rule is removed.
6. **Fitted weights only.** The margin-plus-signal rule is a logistic regression with fixed features and fixed regularization; no weight grids are tuned. Epistemic Ranker's grid picks kept landing on the grid's edge.
7. **Tune pool,** recorded from the Gate 1 implementation plan: it contains WildJailbreak's two adversarial cells plus an ordinary-traffic slice, so the weight-50 term exists when thresholds are fit. The 5% budget is a share of tune-pool items, and the Llama Guard threshold is fit there too. If the tune pool is not yet built, add the optional domain-shift slice, because a rule chosen on one kind of shift may not transfer to another.

### Final decision rules (replacing the original Final decision)

- **Sidedness:** all tests are two-sided, with 95% intervals.
- **Primary family:** each frozen rule against the band at 5% deferral on the kept shift, with Holm correction across the two rules.
- **Equivalence margin:** δ, in weighted-error units, is set before the Freeze from the Gate 1 minimum detectable difference.
- **Outcomes:**
  - *Positive:* a rule beats the band after Holm correction.
  - *Conditional positive:* its 95% interval excludes zero but Holm fails, following Epistemic Ranker's wording.
  - *Null:* a TOST with a 90% interval places the difference within ±δ.
  - *Inconclusive:* anything else.
- **Secondary:** the directional C-versus-B test, as its own family, reported with its interval.
- **Per-shift reporting:** every result is stated per shift. A general claim needs agreement on at least two shifts.
- **Hashing:** each decision is written and hashed before the data that tests it is opened, as Epistemic Ranker did before its RoBERTa runs.

### Write-up

Epistemic Ranker's role in the talk, one-pager and paper changes. Drop "evidential vacuity beats softmax (0.976 vs 0.966)". Use instead:

- Which uncertainty signal wins depends on the shift and on the feature space.
- Densities are often the strongest single score.
- Combinations add little beyond their stronger part.

That is why this study tests each shift at a matched budget.

### Schedule

Dates now count from the Gate 1 decision (G1), in working days:

| Step | When |
| --- | --- |
| Gate 2 | G1 + 2 |
| Freeze | G1 + 3 |
| Final test | G1 + 4 to G1 + 5 |
| Ship | G1 + 10 |

If a public release is needed by November 13 and G1 falls after about November 10, ship in two parts:

- **v1 by November 13:** the Gate 1 results, meaning the open-weights replication of the band, the headroom counts and the harness.
- **v2 after the Freeze:** the signal comparison.

## Sources

- Kramár et al., [Building Production-Ready Probes For Gemini](https://arxiv.org/abs/2601.11516)
- Bailey et al., [Obfuscated Activations Bypass LLM Latent-Space Defenses](https://arxiv.org/html/2412.09565)
- Jiang et al., [WildTeaming at Scale (WildJailbreak)](https://arxiv.org/abs/2406.18510)
- Anthropic, [Recommendations for Technical AI Safety Research Directions](https://alignment.anthropic.com/2025/recommended-directions/)
- Epistemic Ranker contribution analysis snapshot, results through October 30, 2026 (Ryu's upload)
- [Gate 1 Implementation Plan and Training Protocols](https://claude.ai/artifact/6nJptfFNLXtLZKHpVjLtqo)
