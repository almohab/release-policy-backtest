# Backtesting model release policies for clinical decision support systems

Code, protocol and result tables for a study that replays eight ways of choosing which prediction model goes live next, over 11 survey periods of NHANES (1999–2023).

**Main result.** None of the ten hypotheses fixed in advance was supported. Choosing a winner on the latest period, by AUROC, Brier score or net benefit, did not reliably find the better model for the next period, but it changed 34 to 80 test recommendations per 1,000 people at each release.

This is a retrospective simulation on survey participants. It is not a clinical tool, and it must not be used for care.

## Contents

| Path | What it is |
|---|---|
| `PROTOCOL.md`, `PROTOCOL.sha256` | The plan, fixed on 2026-12-30 before any model was trained. It was not entered in a public registry |
| `PROTOCOL_CHANGES.md` | Every later change, and whether results were known then |
| `01_…` to `09_…` | The analysis notebooks, with their output |
| `11_Checks_after_review.ipynb` | Independent recomputation and two exploratory checks. There is no notebook 10 |
| `relpol.py`, `policies.py` | Cohort, models, release policies, bootstrap, tests |
| `make_figures.py` | Draws the three figures from the result tables |
| `outputs/` | Result tables, and predicted risks of the main analysis |
| `figures/` | Figures at 600 dpi |
| `knhanes_replication.py` | A replication for Korean data. **It has not been run, and no Korean result exists** |

## Run it

1. Python 3.13, then `pip install -r requirements.txt`.
2. Run notebook 01. It downloads the public files from the National Center for Health Statistics.
3. Run notebooks 02 to 09 in order, then 11.
4. Run `python make_figures.py`.

Notebook 04 skips training when `outputs/pred_*_main.npz` exists. Delete these files to train again. All random numbers start from the seed 20261230. A repeat of the main training on the same machine gave identical predictions.

## Data

NHANES files are published by the National Center for Health Statistics: https://wwwn.cdc.gov/nchs/nhanes/. They are not copied here. The SHA-256 of each file is in `release_policy_study/browser_sha256.json`.

Never add KNHANES files to this repository. Their use is bound to a personal pledge to the Korea Disease Control and Prevention Agency.

## Use of AI

The use of generative AI in this study is described in the paper.
