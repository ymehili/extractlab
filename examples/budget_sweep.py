"""How many queries does it take to clone a model? Sweep the budget.

Run with:  python examples/budget_sweep.py
"""
from extractlab.arena import Experiment, run_match

exp = Experiment.from_dataset("digits", seed=0)
print(f"victim accuracy {exp.victim_accuracy():.3f}\n")
print(f"{'budget':>7}  {'selection':<9}{'hard LA':>9}{'soft LA':>9}")
for budget in (25, 50, 100, 200, 400):
    exp.budget = budget
    for selection in ("random", "hybrid"):
        kwargs = {"selection": selection, "epochs": 60}
        hard = run_match(exp, "hard", attack_kwargs=kwargs).defended.label_agreement
        soft = run_match(exp, "soft", attack_kwargs=kwargs).defended.label_agreement
        print(f"{budget:>7}  {selection:<9}{hard:>9.3f}{soft:>9.3f}")
