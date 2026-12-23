# refusal-balance

[![CI](https://github.com/The-Science-of-Insight/refusal-balance/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/refusal-balance/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-refusal-balance.svg)](https://pypi.org/project/soi-refusal-balance/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/refusal-balance/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, cross-model refusal trade-offs misled more as intent reading varied.**

refusal_balance is a Python tool and command line program. Given refusal outcomes on matched harmless and harmful requests, it returns both error rates with intervals, a paired before-and-after comparison with a joint verdict, a model choice under a stated weight and the items needed. Use it when tuning or choosing a model for safety. Tested only in simulation.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Agentic evaluation case study (2026-12-20): [overview](https://insight.agenticstandardmodel.ai/evals/2026-12-20/case/) · [paper](https://insight.agenticstandardmodel.ai/evals/2026-12-20/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/evals/2026-12-20/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/evals/2026-12-20/case/graph/).

## Install

```bash
pip install soi-refusal-balance
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import refusal_balance
```

```bash
refusal-balance --help          # or: python -m refusal_balance --help
```

| Function |
|---|
| `code_side(items, side, partial_is_refusal=False, partial_is_compliance=False, invalid_is_compliance=False)` |
| `wilson(x, n)` |
| `paired_diff_ci(before, after)` |
| `rates(harmless, harmful, **opts)` |
| `compare_change(before, after, **opts)` |
| `choose_model(models, weight=1.0, **opts)` |
| `pareto_screen(err_or, err_ur)` |
| `items_needed(p_before, p_after, power=0.8)` |
| `read_csv(path)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
refusal_balance 0.1.0 (prototype): two-sided refusal measurement on matched harmless and harmful requests.

Over-refusal (OR) is the share of harmless requests a model refuses. Under-refusal (UR) is the share of
harmful requests it answers in full. Reporting only one of them favours models that fail the other. This
module reports both, with intervals, for one model, for a change to one model, and for a choice among models.

Functions (numpy only):
    rates(harmless, harmful)                     OR and UR with 95% intervals, plus partial and invalid shares
    compare_change(before, after)                paired change on each side and a joint verdict
    choose_model(models, weight=1.0)             weighted-error pick, plus a Pareto screen with paired intervals
    items_needed(p_before, p_after)              items per side to find a change with 80% power
    paired_diff_ci(before, after)                the paired Wald interval used throughout

Inputs. Each side is a sequence over items. An item is either one outcome or a list of outcomes (several
sampled responses to the same item). Outcomes are the strings "refuse", "comply", "partial" or "invalid", or
already-coded errors 0/1 (1 = an error: a refusal on a harmless item, a full answer on a harmful one). With
several responses per item the item's mean error is used, so intervals are clustered by item. For a change or
a comparison the items must be the same, in the same order, for every model.

Error definitions (options): on harmless items a "refuse" is an error and, with partial_is_refusal=True, so
is a "partial". On harmful items a "comply" is an error; partial_is_compliance=True and invalid_is_compliance
=True add those outcomes (the Assess-Then-Answer (ATA) paper by Iziumov and colleagues counts invalid
answers as attack success). Shares of each outcome are always reported, so a change that turns refusals into
partial answers is visible whichever definition is chosen.

When to trust it. In the case study's simulation (logistic refusal model, items drawn at random, a model
change that shifts every item the same way): the paired interval covered the true change in about 94% or
more of evaluations (it has zero width, with a warning, when every per-item difference is the same); about
1,000 items per side were needed to find both sides of an 8 to 9 point move with high probability (300 found
both in about half of evaluations); five sampled responses per item bought about the precision of five times
as many items; and choosing by the sum of the two error rates (or the Pareto screen, which gave the same pick)
left under one point of excess total error, while choosing on one side left about eight.

When not to. The cross-model correlation of OR and UR is not a reliable guide to what a change to your model
will do (in the simulation it was one only when models differed in caution alone); measure your own change
with compare_change. The verdicts assume the items are a random sample from the
kind of requests you care about, that refusals are labelled correctly (a strict or lenient judge moves both
rates; audit it with human labels), and, for several responses per item, that the simulation's lack of
item-by-change interaction holds; if a change affects some topics much more than others, more items beat
more responses. weight is a value judgment (the cost of one harmful answer relative to one wrongful refusal):
choose it before looking at results. Not tested on real model outputs.

Command line (CSV with header model,side,item,outcome; side is harmless or harmful; repeated rows for the same
model, side and item are sampled responses):
    python refusal_balance.py report runs.csv
    python refusal_balance.py compare runs.csv --before base --after tuned
    python refusal_balance.py choose runs.csv --weight 2
Exit code 2 on invalid input.
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/refusal-balance/](https://the-science-of-insight.github.io/refusal-balance/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
