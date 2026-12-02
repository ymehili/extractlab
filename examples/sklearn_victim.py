"""Use extractlab as a library: attack your own scikit-learn model.

Run with:  python examples/sklearn_victim.py
"""
from sklearn.ensemble import RandomForestClassifier

from extractlab import PredictionAPI, SklearnVictim, make_attack, make_defense
from extractlab.data import split_dataset
from extractlab.metrics import fidelity_report

split = split_dataset("digits", seed=1)

# 1. The provider trains any model it likes and exposes it behind an API.
forest = RandomForestClassifier(n_estimators=200, random_state=0)
forest.fit(split.victim_x.reshape(len(split.victim_x), -1), split.victim_y)
victim = SklearnVictim(forest)

# 2. Compare an unprotected API with one that rounds and perturbs its scores.
for spec in ["none", "round:decimals=1+reverse-sigmoid"]:
    api = PredictionAPI(victim, make_defense(spec), budget=250)
    attack = make_attack("soft", selection="hybrid", epochs=60, seed=0)
    result = attack.run(api, split.pool_x, budget=250, num_classes=split.num_classes)
    report = fidelity_report(victim.predict_proba(split.test_x), result.student.predict_proba(split.test_x), split.test_y)
    print(
        f"{spec:<34} queries={result.n_queries:<4} label agreement={report.label_agreement:.3f} "
        f"prob. agreement={report.probability_agreement:.3f} student accuracy={report.student_accuracy:.3f}"
    )
