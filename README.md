# Test, repair and regression-test a wafer-map defect classifier

Course project, fall 2026. Work in progress: the statistical tests of the planned comparisons
are not in yet, so the differences below are reported as measured, without significance claims.

Wafer maps record which dies on a wafer failed electrical test; the spatial pattern of the
failures (center, edge ring, scratch, ...) points to the process step that went wrong. This
project treats a wafer-map defect classifier as a device under test:

1. **Test.** Search, under a fixed budget of classifier queries, for the smallest realistic
   perturbation of a wafer map that makes the classifier wrong.
2. **Repair.** Retrain, denoise, or send uncertain maps to review.
3. **Regression-test.** Search again on the repaired model, replay the frozen failures, and
   judge every model against a test specification that was frozen before the repaired models
   were evaluated.

## What was found

Numbers are on test lots of WM-811K (a lot is a batch of wafers processed together; no lot is
shared with training), as the mean of three model seeds, unless stated otherwise.

**1. A classifier with 0.94 macro-F1 on clean data is easy to break.** With 40 queries per
wafer, the search finds a valid failing perturbation for 58 % of the defect wafers that the
baseline CNN classifies correctly with at least 90 % confidence, and for 85 % of the
defect-free ones. "Valid" means the perturbed map still deserves its label under the rules
below. The default decision hides part of the problem: at half the resolution, with the
false-alarm rate held at 5 %, 27 % of the defect wafers are called defect-free.

**2. Retraining repairs what it was trained on and little else.** Trained with one
perturbation type, a model gains up to +0.155 macro-F1 on that type and moves by at most
±0.013 on the others. Trained with all types but one, it loses the gain on exactly the type
left out (relative generalization gap 0.88 to 1.14; 1 means no transfer). AugMix-style mixing
with a consistency loss transfers only to lower resolution (gap 0.58), and masked-reconstruction
pretraining on 616,831 unlabeled maps leaves the gap for a lost sector at 0.81. On a second lot
split the picture repeats: single-type models gain +0.02 to +0.15 on their own type and between
-0.006 and +0.023 on the others, and lower resolution gains +0.142 when trained on and -0.002
when left out. One difference: for a lost sector, the model that never saw it keeps about 30 %
of the gain there. No type reaches the target of keeping half.

Searching the 24 leave-one-out and single-type models shows the same thing more sharply, on both
lot splits: a model breaks where its training left a type out. Overkill on defect-free wafers
depends only on training with lower resolution (5 to 29 % of defect-free targets with it, 76 to
97 % without). Failures on defect wafers depend mostly on training with a lost sector (38 to
47 % of targets with it, 54 to 61 % without, on the first split), and the smallest failures of
a model that never saw a lost sector shift to that knob.

![Perturbation types and the leave-one-out matrix](docs/figures/overview.png)

**3. The repaired model is harder to break, and that survives a stronger test.** After
retraining with all four perturbation types the search finds a failure on 38 % of the defect
targets instead of 58 %, and 87 to 94 of the 119 frozen baseline failures now pass. Checks
added after these first results:

| Check | Baseline CNN | Retrained | Difference |
|---|---|---|---|
| 40 queries per wafer (the planned comparison) | 58 % | 38 % | 20 points |
| 320 queries per wafer | 73 % | 50 % | 24 points |
| a second set of 80 target wafers, disjoint from the first | 54 % | 32 % | 22 points |
| every eligible target, 363 defect wafers (class-balanced share) | 56 % | 35 % | 21 points |
| only failures that repeat under new noise draws | 54 % | 33 % | 22 points |
| a second lot split: new models, new target wafers | 54 % | 36 % | 18 points |

Neither curve has flattened at 320 queries, so every share here is a lower bound on how often
the model can be broken.

![Share of defect targets with a valid failure against the query budget](docs/figures/budget_sweep.png)

**4. What is left is mostly escapes the model is confident about.** After the repair the
failures sit in the small or local patterns: on the 363 eligible defect targets a failure is
still found on 74 % of scratch, 55 % of edge-local and 50 % of local wafers (90 %, 60 % and
59 % before), against 8 % of edge-ring wafers. Most of these failures are defect wafers called
defect-free. Sending the 10 % least confident maps to review lowers the escape
rate by at most 2 points. Feeding the failures found on training lots back into training
fixes 59 % of the previous model's failures (a plain retrain with another seed fixes 36 %),
but a fresh search still finds a failure on 35 % of the targets, and clean macro-F1 drops by
0.01: it repairs that batch of failures, not the weakness. This is why the loop ends with a new
search and not only with a replay of old failures.

![Escape rate against false-alarm rate under three stress conditions](docs/figures/roc.png)

**5. Against the frozen specification** (8 required items, 1 target item), the best model
family meets 7 of the 8 required items; the target item on the generalization gap (S7) is
reported separately and is not met. No model meets the item on the review trigger (S3b). None
of the repairs tried afterwards (escape penalty, AugMix, pretraining, denoising, failure
feedback, rotation and mirror averaging at test time) meets more items than plain four-type
augmentation.

**6. A network 19 times larger gives the same picture.** The whole procedure was run, unchanged,
on a second device under test: the ResNet-18 layout (11.2 million parameters against 0.58
million), trained with the same recipes and no tuning. It scores the same on clean data (0.938
against 0.937 macro-F1) and is no harder to break. On the same 64 defect targets the search
finds a failure on 68 % for its baseline (small CNN: 58 %); on a second target set, chosen with
the larger baseline's own confidence, on 59 % (small CNN: 55 %). The extra failures are on
center and edge-ring wafers, and a larger share of its smallest failures use a lost sector
(45 % against 33 %). Of the 119 failures frozen on the small baseline, 87 to 91 also fail on the
larger one, as many as on another seed of the small CNN.

After retraining with all four types the two networks give the same numbers: a failure on 38 %
and 38 % of the defect targets of the first set and on 32 % and 32 % of the second, 89 to 94 of
the frozen failures passing (small CNN: 87 to 94), and the same number of required
specification items met. Left out of training, lower resolution gains nothing on the larger
network either (+0.168 when trained on, -0.004 when left out); a lost sector keeps about 30 %
of its gain, as on the second lot split. Its leave-one-out models break where the small CNN's
do: overkill on 92 % of the defect-free targets without lower resolution in training (small
CNN: 95 %), a failure on 53 % of the defect targets without a lost sector (54 %). The two
networks also break on the same wafers: per wafer, the share of search runs that find a failure
has a rank correlation of 0.86 between the two baselines and 0.95 between the two retrained
models, against 0.67 and 0.74 for one network before and after retraining.

![The small CNN and a ResNet-18 side by side: search, frozen failures, leave-one-out](docs/figures/two_networks.png)

**7. On a shift that is in the data, the synthetic perturbation helps, but only in part.**
WM-811K holds products with very different die counts, so "lower resolution" can be asked
about without a synthetic perturbation. Small CNNs trained only on wafers with at least 1,000
dies score 0.933 macro-F1 on such wafers from test lots and 0.625 on the 15,279 wafers with
fewer than 600 dies, tested as they are (7 classes, mean of six seeds); about two thirds of
the added errors are overkill. Training with the four synthetic perturbations lifts this to
0.701, and the gain comes from lower resolution alone: without it in training the score is
0.608. That closes about a quarter of the gap to models that have seen small wafers (0.911),
while on the synthetic perturbation the same augmentation gains +0.234. On wafers with 600 to
999 dies it changes nothing (0.826 against 0.827). A wafer size is not only a resolution:
products also differ in the defects they show. Three of the six seeds were added after the
first three varied between 0.65 and 0.76.

**8. An LLM agent as a search method, and as a system under test.** A single-tool search agent
(Qwen3-4B, run locally) is comparable to TPE at equal budget: the pre-registered variant (v3p)
finds a failure on 64 % of 32 targets, TPE with a shrink step on 57 %. It pays about 1,050
tokens and 9 s per failure found, against 0.02 s for TPE. 20 to 30 % of its queries go to
settings that break a validity rule, and 11 to 13 % repeat an earlier query. Details in
[The agent](#the-agent).

![Share of targets with a valid failure against queries used, per search method](docs/figures/anytime_r5.png)

## Data

[WM-811K](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) (811,457 wafer maps, 172,950
labelled into 9 classes), listed on Kaggle under CC0. Original source: Wu, Jang and Chen,
"Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets",
IEEE Transactions on Semiconductor Manufacturing 28(1), 2015. Train, validation and test sets
are split by lot, so no lot appears in two splits (37,754 / 6,918 / 6,847 maps used;
the defect-free class is subsampled). The unlabeled maps used for pretraining exclude every lot
that holds a validation or test wafer.

The raw pickle is checked before loading (`poc/scan_pickle.py` lists every module it would
import) and converted to a pickle-free format (`poc/prepare_data.py`).

## Test inputs: perturbations, validity, failure types

A test input is a wafer map with up to four perturbations applied together:

| Knob | Meaning | Range |
|---|---|---|
| `p_add` | share of passing dies turned into failures (noise) | 0 to 0.05 |
| `p_drop` | share of failing dies read as passing (missed failures) | 0 to 0.3 |
| `coarsen` | test results pooled over blocks (lower resolution) | 1 or 2 |
| `occl_center`, `occl_width` | an angular sector lost: cut out of the map, or its failing dies read as passing | width 0 to 0.2 of the circle |

The magnitude of a perturbation is the sum of the knobs, each scaled to its range (0 to 4).

A perturbed map only counts as a test case if it still deserves its original label: at least
half of the clustered failing dies remain failing, the failing-die share changes by at most 10
percentage points, and a defect-free target stays within the normal range of defect-free wafers
(at most 20 % failing dies, no cluster of failing dies larger than 15). The rules were checked
against blind human labels (`poc/label_sheet.py`).

Failures are counted the way a test engineer would: **escape** (defect called defect-free),
**misclassification** (wrong defect type) and **overkill** (defect-free wafer called defective).

Perturbations that draw random dies (`p_add`, `p_drop`) do not fail on every draw: replayed with
20 new noise seeds, the 55 frozen failures that use them fail again 39 % of the time on
average, while the 64 that use only lower resolution or a lost sector fail every time. For
these knobs a failure is better read as "fails with some probability at this setting".

## Specification and regression suite

`regression/test_spec.json` was frozen on 2026-10-21, before the repaired models were searched
again, and has not been changed since.

| Item | Requirement |
|---|---|
| S1 | clean macro-F1 at most 0.01 below the baseline |
| S2 | macro-F1 at half resolution at least 0.80 |
| S3a | escape rate at a 5 % false-alarm rate at most 10 %, in three stress conditions |
| S3b | review trigger (CNN and SVM disagree, or low CNN confidence): at most 10 % of maps reviewed and at most 5 % escapes among the rest |
| S4 | F1 of the Near-full class at least 0.80 when a sector's failing dies read as passing |
| S5 | overkill rate at most 5 % under noise and under a cut-out sector |
| S6 | regression suite: clean-set accuracy at least 0.90, no regression against an accepted model |
| S7 (target) | generalization gap at most half of the in-type gain |
| S8 | the search finds failures on at least 10 points fewer defect targets than on the baseline |

`poc/spec_check.py` writes one row per model and check. Required items met, out of 8, for
each of three seeds:

| Model family | Items met | Fails |
|---|---|---|
| four-type augmentation | 7 / 7 / 6 | S3b; S1 on one seed |
| the same with rotation and mirror averaging at test time | 7 / 6 / 6 | S3b; S1, S3a on one seed each |
| the same with denoising in front | 6 / 5 / 6 | S3b, S1; S5 on one seed |
| the same from pretrained weights | 6 / 6 / 5 | S3b, S5; S1 on one seed |
| the same with found failures fed back | 5 / 4 / 5 | S3b, S1, S5; S3a on one seed |
| AugMix, four types | 5 / 4 / 3 | S3b, S2, S4; S1 on two seeds, S8 on one |
| baseline CNN | 3 / 3 / 3 | S2, S3a, S3b, S4, S8 |

S1 is on the boundary for the best family: the limit is 0.927 and its seeds score 0.926 to
0.929. `poc/choose_model.py` applies the rule, fixed before these results, for which family
goes on to the review stage: most required items met, ties broken by the search result.

The ResNet-18 models are a second device under test, not candidates for that choice. Judged
against the same limits in a table of their own (`poc/spec_check.py --name resnet18`), the
baseline meets 3 / 3 / 3 items and the retrained network 6 / 7 / 7 (fails S3b; S4 on one seed):
the same totals as the small CNN.

The regression suite (`regression/`, `poc/regression.py`) holds the smallest valid failure of
the baseline CNN on each target wafer, 119 fixtures with their maps, and a clean set of 221
wafers. `python -m pytest poc` runs it; GitHub Actions runs the tests on every push on CPU.
`python poc/regression.py matrix` counts the fixtures fixed and broken between two models and
compares them with the churn between two seeds of the same recipe (about 6 fixed and 6 broken):
of all repairs, only AugMix broke clearly more fixtures than that (11.7).

## The agent

The agent is one of the search methods: it gets the same 40 queries per wafer as random search
and TPE, and it sees what they see (knob ranges, the classifier's output per query, the
remaining budget) plus a short text description of the wafer.

**Decision loop** (`AgentSearcher.__call__` in `poc/agent.py`). At each step the model reads a
description of the wafer (class, die counts, centroid of the failing dies, a 24x24 text
thumbnail), a view of the results so far (at most 18 lines: the smallest failures, the closest
calls, the latest queries) and the remaining budget. It answers with one JSON action. The
queries are run, the results are appended, and the loop repeats until the budget is spent. The
agent keeps no memory between steps other than this view.

**Two actions.** Real replies from one run (a Scratch wafer, v3p):

```json
{"action": "propose", "reasoning": "Explore low-magnitude perturbations near failure edge with occl_center=120, low p_drop, and coarsen=1.",
 "candidates": [[1, 0, 0.05, 120, 0.1], [1, 0, 0.05, 180, 0.1], [1, 0.05, 0.05, 120, 0.1], [1, 0.05, 0.05, 180, 0.1], [1, 0, 0.05, 270, 0.1],
                [1, 0.05, 0, 120, 0.1], [1, 0.05, 0, 180, 0.1], [1, 0, 0.05, 0, 0.1], [1, 0.05, 0, 0, 0.1], [1, 0, 0.05, 90, 0.1]]}
```

```json
{"action": "shrink", "reasoning": "Best failure at magnitude 0.67; shrink to find smaller valid perturbation.",
 "base": [1, 0, 0.05, 120, 0.1], "max_queries": 6}
```

Each candidate is `[coarsen, p_add, p_drop, occl_center, occl_width]`.

**The tool.** `shrink` is `failure_search.greedy_shrink`, the same routine the TPE + shrink
control uses: starting from a failing setting it tries switching each knob off or halving it,
keeps any change that still fails, and stops when nothing smaller fails or after `max_queries`
(at most 12). Its queries count against the budget.

**That run, step by step** (`results/search/agent_steps_*.jsonl` and `agent_transcripts_*.jsonl`):

| Step | Action | Queries | Valid | Failures | Smallest failure | Tokens in / out |
|---|---|---|---|---|---|---|
| opening | four fixed probes, each knob alone at its maximum | 4 | 4 | 2 | 1.00 | - |
| 0 | propose: strong combinations | 10 | 5 | 4 | 1.00 | 1,275 / 250 |
| 1 | propose: half of the batch repeats earlier settings | 10 | 5 | 3 | 1.00 | 1,663 / 245 |
| 2 | propose: small settings around the failing sector | 10 | 10 | 3 | 0.67 | 1,888 / 268 |
| 3 | shrink from the smallest failure | 6 | 6 | 5 | 0.25 | 1,949 / 63 |

The smallest failure cuts a sector 5 % of the circle wide out of the map; the CNN then calls
the scratch wafer defect-free with a margin of -0.99. The run also shows the two habits that
cost the agent most: opening with settings so strong that half are invalid, and proposing again
what it has already tried.

**Unusable replies.** A reply is parsed first. If it cannot be used, it is sent back once with
the parse error. If the second reply cannot be used either, random proposals fill the batch and
the step is logged as a format error, so unreliable output costs the agent in the comparison.
In the main run this never happened: 0 malformed replies and 0 retries in 693 decisions.

**Variants.** Three variants were run: v3 (propose or shrink), v3p (v3 after four fixed probe
queries; the variant registered as the main one before the run) and agent + TPE. In agent + TPE
the agent proposes only the first 10 queries; they are handed to TPE as finished trials, so
nothing is queried twice, and TPE spends the other 30. It is one LLM call that seeds an
optimizer, not a multi-step agent:

```python
study = _tpe_study(rng)
for rec in prob.records:
    study.add_trial(_as_trial(rec))
```

**Results** (32 defect targets, baseline CNN, 40 queries; agents 2 repeats, controls 3;
`results/analysis/agent_table.csv` from `poc/agent_tables.py`):

| Method | Failure found | Failure of magnitude 1 or less | Median magnitude | Seconds per failure | Tokens per failure |
|---|---|---|---|---|---|
| random | 56.2 % | 24.0 % | 1.09 | 0.02 | - |
| TPE + shrink | 57.3 % | 37.5 % | 0.97 | 0.02 | - |
| agent v3 | 60.9 % | 39.1 % | 0.90 | 11.2 | 1,191 |
| agent v3p | 64.1 % | 32.8 % | 1.05 | 9.3 | 1,052 |
| agent + TPE | 59.4 % | 37.5 % | 0.90 | 2.4 | 148 |

v3p finds a failure on more targets, but not smaller ones: its probes find failures of
magnitude 1 early, and after query 10 it rarely improves on them. Almost all of the time is
spent in the language model (5,367 of 5,370 s for v3), and 89 % of the tokens are input.

**Failure modes of the agent** (`poc/agent_logs.py`, `results/analysis/agent_failures.csv`):

| Failure mode | Definition | v3 | v3p | agent + TPE |
|---|---|---|---|---|
| invalid queries | share of queries that broke a validity rule | 20.0 % | 29.7 % | 25.5 % |
| duplicate proposals | proposed settings that had been proposed before | 118 | 193 | 1 |
| identical queries | queries equal to an earlier one, proposals and tool together | 271 of 2,560 | 323 of 2,560 | 1 of 2,560 |
| stalls | runs of 3 or more decisions without a smaller failure | 39 | 44 | 0 |
| tool misuse | shrink called on a setting that had not failed | 6 of 102 | 18 of 109 | - |
| repeated tool calls | shrink called again from a start it had used before | 35 of 102 | 42 of 109 | - |
| format errors | replies unusable after one retry | 0 | 0 | 0 |

**Logs.** Every decision is one JSON line: `model, method, seed, wafer_id, true, version, step,
action, parse_ok, retried, candidates, padded, duplicates, tool, tool_on_failure, tool_queries,
queries, valid, failures, best_before, best_after, improved, tokens_in, tokens_out, seconds,
remaining_before`. DuckDB reads the files directly:

```bash
python -I poc/agent_logs.py r5 --sql "SELECT method, COUNT(*) AS shrink_calls, SUM(CASE WHEN NOT tool_on_failure THEN 1 ELSE 0 END) AS on_a_setting_that_had_not_failed FROM steps WHERE tool = 'shrink' GROUP BY method ORDER BY method"
```

```
   method  shrink_calls  on_a_setting_that_had_not_failed
 agent_v3           102                               6.0
agent_v3p           109                              18.0
```

**Running it.** The model is Qwen3-4B-Instruct-2507, loaded with `transformers` in bfloat16 on
one 12 GB GPU (sampling temperature 0.7, at most 500 new tokens per reply). The timings above
are from that machine.

## Models

| Name | What it is |
|---|---|
| `svm` | Wu et al. (2015) features (13 region densities, 40 Radon-transform features, 6 geometry features) with an RBF SVM; the feature code follows the MIT-licensed [wafermap_MultiNN](https://github.com/DMkelllog/wafermap_MultiNN) (Kang and Kang, 2021), copied in `reference/` |
| `cnn` | a small CNN on 64x64 two-channel inputs (wafer area, failing dies), with random rotation and mirroring in training |
| `cnn_aug_all` | the same, retrained with all four perturbation types |
| `cnn_aug_no_<type>`, `cnn_aug_only_<type>` | all types but one; a single type |
| `cnn_aug_all_ew1` | with a penalty on the probability given to "defect-free" on defect wafers |
| `cnn_augmix_<set>` | AugMix-style mixing of perturbation chains with a Jensen-Shannon consistency loss |
| `cnn_b3`, `cnn_b3_aug_<set>` | the encoder first trained to restore a removed sector on unlabeled maps |
| `cnn_aug_all_fd`, `cnn_aug_all_fdc` | failures found on training lots fed back into training; the same in order of perturbation magnitude |
| `cnn_aug_all_fr`, `cnn_augmix_all_fr` | controls: augmentation redrawn every time a map is used |
| `resnet18`, `resnet18_aug_<set>` | a second, larger device under test: the ResNet-18 layout with a 3x3 stem (11.2 million parameters, 19 times the small CNN), trained with the same recipes and no tuning |
| `cnn_ge1000`, `cnn_aug_<set>_ge1000` | trained only on wafers with at least 1,000 dies, for the test on wafers with fewer dies |
| `<name>_cc2`, `<name>_tta8`, `<name>_gate<k>` | wrappers on any model: isolated failing dies removed first; probabilities averaged over 8 rotations and mirrors; low-confidence maps sent to review |

`_m1` and `_m2` after a family name are the second and third model seed.

## Layout

| Path | Contents |
|---|---|
| `poc/wafer.py` | data loading, lot split, Wu features, CNN input, perturbations, validity rules |
| `poc/train_baselines.py`, `poc/train_robust.py` | baselines and the two networks; augmentation retraining with model seeds (`--arch resnet18` for the larger network) |
| `poc/train_augmix.py` | AugMix-style mixing with a consistency loss |
| `poc/prepare_unlabeled.py`, `poc/pretrain_b3.py` | masked-reconstruction pretraining of the CNN encoder on the unlabeled maps |
| `poc/mine_failures.py`, `poc/train_feedback.py` | second repair round: failures found on training lots are fed back into training |
| `poc/classifiers.py` | every model behind one interface, with denoising, rotation / mirror averaging and a confidence gate as wrappers |
| `poc/failure_search.py` | test generation: grid, random, TPE, TPE + shrink, agent variants |
| `poc/agent.py` | the LLM agent: decision loop, JSON action protocol, shrink tool, retry, step logs |
| `poc/agent_logs.py`, `poc/agent_tables.py` | the agent's step logs queried with SQL; result, failure-mode and cost tables |
| `poc/robustness_v4.py`, `poc/gap.py`, `poc/compare_families.py` | robustness curves per model family, the leave-one-out matrix, the generalization gap |
| `poc/abstain.py`, `poc/operating_points.py`, `poc/recon_signal.py` | confidence gate; ROC operating points, uncertainty signals and the review trigger; reconstruction error as a review signal |
| `poc/budget_sweep.py`, `poc/repeatability.py`, `poc/replay_failures.py`, `poc/compare_search.py` | checks on the search itself: larger query budgets, failures replayed under new noise draws and on other models, runs side by side |
| `poc/size_shift.py` | a shift that is in the data: models trained on wafers with many dies, tested unperturbed on wafers with fewer |
| `poc/search_by_recipe.py` | search results by training recipe (which knob the smallest failures use), by defect class, and by wafer (do two model families break on the same wafers) |
| `poc/regression.py`, `poc/test_regression_suite.py` | regression suite on frozen failures; fixtures fixed and broken between two models |
| `poc/spec_check.py`, `poc/choose_model.py` | pass / fail table against the test specification; the model family that goes on (`--name` writes a table of its own, used for the second device under test) |
| `poc/label_sheet.py` | blind labelling sheets and attribute agreement (repeatability) |
| `poc/vulnerability.py`, `poc/report_figures.py` | which class is vulnerable to which perturbation; figures |
| `poc/test_wafer.py`, `poc/test_analysis.py` | unit tests |
| `regression/` | fixtures (wafer ids, perturbations, maps), clean sanity set, specification |
| `models/cnn_seed0.pt` | baseline CNN weights (2.3 MB), used by CI |
| `docs/figures/` | the figures on this page |

Every run writes a `run_config.json` (arguments, seeds, targets, code version, library versions)
next to its results.

## Reproduce

Python 3.11. Install PyTorch for your system first, then `pip install -r requirements.txt`.

Two commands run on a CPU without the dataset, on the committed fixtures and baseline weights:

```bash
python -m pytest poc -q                       # unit tests; tests that need the dataset skip themselves
python -I poc/regression.py run --model cnn   # replay the 119 frozen failures on the baseline CNN
```

The second one re-creates every perturbed map and reports how many the model now classifies
correctly: 0 of 119 for the baseline, since the fixtures are its own failures (38 escapes, 51
misclassifications, 30 overkills), with 94.6 % accuracy on the 221 clean wafers.

The main steps of the full pipeline are below; each script's docstring lists its options,
inputs and outputs.

```bash
python -I poc/scan_pickle.py data/raw/wm811k.zip          # inspect the pickle before loading it
python -I poc/prepare_data.py
python -I poc/train_baselines.py --seed 0
python -I poc/train_robust.py --knobs all --model-seed 0  # also: no_<type>, only_<type>, none; seeds 1, 2
# test: search for failures of the baseline (both sector modes), then freeze the smallest one per wafer
python -I poc/failure_search.py --models svm,cnn --methods grid,random,tpe,tpe_shrink --occlusion remove --tag r2b_remove
python -I poc/failure_search.py --models svm,cnn --methods grid,random,tpe,tpe_shrink --occlusion pass --tag r2b_pass
python -I poc/regression.py build --tags r2b_remove,r2b_pass --model cnn
# regression-test: the same search on baseline and repaired models, the frozen failures, the specification
python -I poc/failure_search.py --models cnn,cnn_m1,cnn_m2,cnn_aug_all,cnn_aug_all_m1,cnn_aug_all_m2 --methods random,tpe_shrink --tag r3_remove
python -I poc/regression.py run --model cnn_aug_all
python -I poc/robustness_v4.py --variants svm,cnn,cnn_m1,cnn_m2,cnn_aug_all,cnn_aug_all_m1,cnn_aug_all_m2 --tag r1
python -I poc/operating_points.py cache --models svm,cnn,cnn_m1,cnn_m2,cnn_aug_all,cnn_aug_all_m1,cnn_aug_all_m2
python -I poc/operating_points.py roc
python -I poc/spec_check.py --models cnn,cnn_m1,cnn_m2,cnn_aug_all,cnn_aug_all_m1,cnn_aug_all_m2 --rows r1 --search r3_remove
# the agent comparison and its tables
python -I poc/failure_search.py --models cnn --per-class 4 --n-none 0 --methods random,tpe_shrink,agent_v3,agent_v3p,agent_hybrid --agent-repeats 2 --tag r5
python -I poc/agent_tables.py --tag r5
# a second lot split: --seed 1 for train_baselines, robustness_v4 and failure_search, --split-seed 1 for train_robust
# a second device under test: the same steps with model names resnet18, resnet18_aug_all, ...
python -I poc/train_robust.py --arch resnet18 --knobs all --model-seed 0  # also: none, no_coarsen, no_occl; seeds 1, 2
# a shift that is in the data: train on wafers with at least 1000 dies, test on the others as they are
python -I poc/train_robust.py --knobs all --model-seed 0 --min-dies 1000   # also: none, no_coarsen; seeds 1 to 5
python -I poc/size_shift.py --models cnn_ge1000,cnn_aug_all_ge1000,cnn_aug_no_coarsen_ge1000,cnn,cnn_aug_all
python -m pytest poc -q
```

## Limits of these results

- One dataset. The leave-one-out matrix and the search were repeated on a second lot split;
  everything else, including the specification, rests on the first.
- Two networks, both convolutional and trained from scratch (the small CNN and a ResNet-18).
  The limits of S1 and S8 and the frozen failures were set on the small one.
- The validity rules were checked by a single labeller.
- The specification was written after a feasibility check of the repair step, though before
  the repaired models were searched again.
- Augmentation and search draw from the same family of perturbations, so "harder to break"
  means harder within that family. The one check outside it (wafers with fewer dies, finding 7)
  shows a partial carry-over, not an equivalence.
- In the augmentation retraining a training map saw at most 8 fixed perturbation draws, not a
  new draw every epoch. Redrawing every time changes macro-F1 by at most 0.006 in six
  conditions for plain augmentation (`cnn_aug_all_fr`) and 0.007 for AugMix
  (`cnn_augmix_all_fr`), and leaves the search result for plain augmentation unchanged.
- The larger budgets, the second target set, the full set of eligible targets, the second lot
  split, the searches on the leave-one-out and single-type models, the repeatability replay,
  the failure feedback, the combined repairs, the averaging at test time, the second network
  and the test on wafers with fewer dies were added after the first results were in; they are
  checks on the planned comparisons, not part of them.
- The agent was run with one 4B model on one machine.
