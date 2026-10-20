# Test, repair and regression-test a wafer-map defect classifier

Work in progress (course project, fall 2026).

Wafer maps record which dies on a wafer failed electrical test; the spatial pattern of the
failures (center, edge ring, scratch, ...) points to the process step that went wrong. This
project treats a wafer-map defect classifier as a device under test:

1. **Test.** Automatically generate test inputs: search, under a fixed budget of classifier
   queries, for the smallest realistic perturbation of a wafer map that makes the classifier
   wrong. Search strategies compared at equal budget: a fixed grid (a hand-written test plan),
   random search, Bayesian optimisation (TPE), TPE with a greedy shrink step, and a small
   locally run LLM agent that proposes perturbations and can call the shrink step as a tool.
2. **Classify the failures** the way a test engineer would: escape (defect called defect-free),
   misclassification (wrong defect type) and overkill (defect-free wafer called defective),
   reported as absolute counts and as shares.
3. **Repair.** Retrain with perturbation augmentation (leave-one-perturbation-out, three model
   seeds), add connected-component denoising, and send low-confidence maps to human review.
4. **Regression-test.** Re-run the search on the repaired models, check them against a frozen
   test specification, and run a regression suite of validated failures in CI.

## Data

[WM-811K](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) (811,457 wafer maps, 172,950
labelled into 9 classes), listed on Kaggle under CC0. Original source: Wu, Jang and Chen,
"Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets",
IEEE Transactions on Semiconductor Manufacturing 28(1), 2015. Train, validation and test sets
are split by production lot, so no lot appears in two splits.

The raw pickle is checked before loading (`poc/scan_pickle.py` lists every module it would
import) and converted to a pickle-free format (`poc/prepare_data.py`).

## Baselines

- Wu et al. (2015) features (13 region densities, 40 Radon-transform features, 6 geometry
  features) with an RBF SVM; the feature code follows the MIT-licensed
  [wafermap_MultiNN](https://github.com/DMkelllog/wafermap_MultiNN) (Kang and Kang, 2021),
  copied in `reference/`.
- A small CNN on 64x64 two-channel inputs (wafer area, failing dies).

## Perturbations and validity

Added noise, missed failures, lower resolution (coarsening), and a lost sector (cut out of the
map, or failing dies read as passing). A perturbed map only counts as a test case if it still
deserves its original label: at least half of the clustered failing dies remain failing, the
failing-die share changes by at most 10 percentage points, and a defect-free target stays
within the normal range of defect-free wafers (at most 20 % failing dies). The rules were
checked against blind human labels; see `poc/label_sheet.py`.

## Layout

| Path | Contents |
|---|---|
| `poc/wafer.py` | data loading, lot split, Wu features, CNN input, perturbations, validity rules |
| `poc/train_baselines.py`, `poc/train_robust.py` | baselines; augmentation retraining with model seeds |
| `poc/failure_search.py` | test generation: grid, random, TPE, TPE + shrink, agent variants |
| `poc/agent.py` | the LLM agent: decision loop, JSON action protocol, shrink tool, retry, step logs |
| `poc/abstain.py` | confidence gate: coverage vs escape rate |
| `poc/robustness_v4.py` | robustness curves per model family and the leave-one-out matrix |
| `poc/regression.py`, `poc/test_regression_suite.py` | regression suite on frozen failures |
| `poc/spec_check.py` | pass / fail table against the test specification |
| `poc/label_sheet.py` | blind labelling sheets and attribute agreement (repeatability) |
| `poc/test_wafer.py` | unit tests |
| `regression/` | fixtures (wafer ids, perturbations, maps), clean sanity set, specification |
| `models/cnn_seed0.pt` | baseline CNN weights (2.3 MB), used by CI |

Every run writes a `run_config.json` (arguments, seeds, targets, code version, library versions)
next to its results.

## Running

Python 3.11. Install PyTorch for your platform first, then `pip install -r requirements.txt`.

```bash
python -I poc/scan_pickle.py data/raw/wm811k.zip          # inspect the pickle before loading it
python -I poc/prepare_data.py
python -I poc/train_baselines.py --seed 0
python -I poc/train_robust.py --knobs all --model-seed 0  # also: no_noise, no_drop, no_coarsen, no_occl, none
python -I poc/failure_search.py --models svm,cnn --methods grid,random,tpe,tpe_shrink --occlusion remove --tag r2_remove
python -I poc/abstain.py pick --models cnn,cnn_aug_all --coverage 90
python -I poc/robustness_v4.py --variants svm,cnn,cnn_aug_all --tag r1
python -I poc/regression.py build --tags r2_remove,r2_pass --model cnn
python -m pytest poc -q
```

The agent uses Qwen3-4B-Instruct-2507 through `transformers` on a local GPU.

## Tests and CI

`python -m pytest poc` runs the unit tests (perturbations, validity rules, failure types,
search budget, shrink tool, agent reply parsing, regression bookkeeping) and the regression suite.
GitHub Actions runs them on every push on CPU; tests that need the full dataset skip
themselves there.
