# extractlab

**A small, reproducible laboratory for model extraction attacks, API-side defenses and query-stream detection.**

A machine-learning model served behind a prediction API can be *cloned*: an attacker sends a few hundred inputs, records the answers, and distils a copy (a "student") that behaves like the original (the "victim"). extractlab lets you run that game end to end on a laptop CPU in seconds, measure how faithful the copy is, and test what a provider can do about it.

It grew out of a course project on model distillation attacks (AI Security & Ethics, Beijing Institute of Technology, 2026) and is a fresh, independent implementation released under the MIT license.

## Features

extractlab is made of three independent components plus shared metrics. Each one can be used on its own from Python or from the command line.

| Component | Module | What it does |
|---|---|---|
| **Attacks** | `extractlab.attacks`, `extractlab.selection` | Hard-label, soft-label (knowledge distillation) and self-training extraction; four query-selection strategies (random, k-center core-set, hybrid, k-means stratified); strict validation of API replies. |
| **Defenses** | `extractlab.defenses`, `extractlab.api` | A budgeted `PredictionAPI` and six output perturbations: Gaussian noise, top-k truncation, rounding, budgeted label flipping, reverse sigmoid, and any chain of them. |
| **Detection** | `extractlab.detection` | Monitors for the query stream: a PRADA-style Shapiro-Wilk detector and a model-free diversity monitor, both able to block a client. |
| **Metrics & arena** | `extractlab.metrics`, `extractlab.arena` | Label agreement, Jensen-Shannon probability agreement, service quality, suppression and combined scores; attack x defense matrices exported to JSON. |

## Install

```sh
git clone https://github.com/ymehili/extractlab
cd extractlab
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Python 3.10+ and a CPU are enough. The default dataset (scikit-learn's 8x8 digits) ships with scikit-learn, so nothing is downloaded. `--dataset mnist` fetches MNIST from OpenML once and caches it in `~/.cache/extractlab`.

## Command line

```sh
extractlab list                                         # available components
extractlab attack --attack soft --defense "flip:rate=0.08"
extractlab attack --attack self-training --defense "noise:sigma=0.2+round:decimals=1" --json
extractlab arena --out results.json                     # every attack against every defense
extractlab detect                                       # how visible is each query-selection strategy?
```

Defense specs use `name:key=value,key=value`, and `+` chains several.

## Python API

```python
from extractlab import PredictionAPI, SklearnVictim, make_attack, make_defense
from extractlab.metrics import fidelity_report

api = PredictionAPI(SklearnVictim(my_fitted_model), make_defense("reverse-sigmoid"), budget=300)
result = make_attack("soft", selection="hybrid").run(api, public_images, budget=300, num_classes=10)
print(fidelity_report(victim_probs_on_test, result.student.predict_proba(test_images)))
```

Any object with `predict_proba(images) -> (N, C)` can be a victim, and any object with `apply(probs, images)` can be a defense. See [`examples/`](examples) for a random-forest victim and a query-budget sweep.

## Example results

`extractlab arena` on digits (seed 0, budget 300, 60 epochs; victim accuracy 0.983). LA = label agreement, PA = probability agreement, LER = label error rate for honest users, SQ = service quality. The full output is in [`results/arena-digits-seed0.json`](results/arena-digits-seed0.json).

| attack | defense | LA | PA | LER | SQ |
|---|---|---:|---:|---:|---:|
| soft | none | 0.975 | 0.958 | 0.000 | 1.000 |
| soft | noise σ=0.2 | 0.969 | 0.757 | 0.000 | 0.931 |
| soft | label flip 8% | 0.972 | 0.959 | 0.078 | 0.941 |
| soft | reverse sigmoid | 0.981 | 0.413 | 0.000 | 0.830 |
| self-training | none | 0.975 | 0.968 | 0.000 | 1.000 |
| hard | none | 0.967 | 0.954 | 0.000 | 1.000 |

The lesson matches the literature: perturbations that keep the top-1 label can wreck the probabilities an attacker copies (PA drops from 0.96 to 0.41), but on an easy task they barely slow down label cloning. Label-changing defenses cost honest users accuracy roughly one-for-one. Detection (`extractlab detect`) flags pure k-center traffic with both monitors and lets random and cluster-stratified traffic through, which illustrates why adaptive attackers mix strategies.

## How it works

[docs/ALGORITHMS.md](docs/ALGORITHMS.md) explains every attack, defense, detector and metric and lists the papers they come from.

## Tests

```sh
pytest -q          # 59 tests, about 10 s on a laptop CPU
```

## Responsible use

extractlab targets models you own or are allowed to test, and is meant for teaching and for evaluating defenses. Running extraction against a third-party service usually violates its terms of use.

## License

MIT, see [LICENSE](LICENSE). Dependencies (NumPy, SciPy, scikit-learn, PyTorch) are BSD-style licensed and compatible.
