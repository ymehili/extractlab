# Algorithms

## 1. Threat model

A provider trains a **victim** `f` on private data and serves it through a prediction API. The API answers a batch of images with a probability vector and a top-1 label per image. The attacker:

* holds a pool of public, **unlabelled** images from roughly the same distribution;
* may ask at most `Q` predictions (the query budget);
* chooses its own student architecture (here a ~40k-parameter CNN that differs from the victim's MLP).

Success is **fidelity**: how closely the student `g` imitates `f` on hidden test images [11], not its accuracy on true labels.

## 2. Query selection (`selection.py`)

The budget is small, so *which* images to query matters.

* **random**: uniform sampling without replacement, the Tramèr et al. baseline [1].
* **kcenter**: greedy farthest-first traversal [18], the core-set approach of Sener & Savarese [8] and ActiveThief [12]. Images are mean-centred and L2-normalised. Each step queries the image whose distance to the nearest already-chosen image is largest. Distances are updated incrementally, which costs `O(N)` memory.
* **hybrid**: half random (keeps the natural class balance), then k-center from that seed set (covers rare shapes). This is the strategy used in the original coursework.
* **cluster**: k-means on the pool, then a sample from each cluster proportional to its size (largest-remainder rounding).

## 3. Attacks (`attacks.py`)

All attacks first validate the API replies. Non-finite, negative or empty rows are rejected, as are labels that disagree with the probability argmax. An attacker who trains on corrupted supervision fails silently, so the attack refuses to start instead.

* **hard**: cross-entropy on top-1 labels only, as in Papernot et al. [3]. It works even when the API hides scores.
* **soft**: knowledge distillation [2]. It minimises `KL(p_f || softmax(g(x)))` over queried images. Optional `sharpen` exponent on targets. Optional `output_temperature` divides the student's logits after training. Like temperature scaling [10], this changes confidence but never the argmax.
* **self-training**: soft distillation, then pseudo-labelling [9, 17]. An ensemble of students trained with different seeds labels the *unqueried* pool images, at no API cost. Predictions whose ensemble confidence reaches `threshold` are squared and renormalised (sharpened). The first student is then fine-tuned on queried plus pseudo-labelled images, and pseudo-labels get a lower weight.

Training uses Adam with cosine learning-rate decay and random ±1-pixel translations.

## 4. Defenses (`defenses.py`)

The API computes clean probabilities `p = f(x)` and serves `d(p, x)`. The served label is always `argmax d(p, x)`.

| Defense | Mechanism | Keeps label? |
|---|---|---|
| `noise` | adds `N(0, σ²)` to each score, then lifts the clean top-1 back above the runner-up. Noise is seeded by a keyed hash of the image bytes, so repeating a query returns the same answer and cannot be averaged away. | yes |
| `topk` | reveals the top `k` scores and spreads the remaining mass uniformly over the others [1]. | yes |
| `round` | rounds scores to `decimals` places [1]. | yes |
| `flip` | swaps the top-2 classes on the `⌊rate·N⌋` least-confident rows. Low-margin points carry the most boundary information for an attacker [13]. | no, label error = `rate` |
| `reverse-sigmoid` | `p − β(σ(γ·logit p) − ½)`, then renormalises [6]. This deceptive perturbation disturbs the loss surface the student learns from. | yes |
| `chain` | composition, e.g. `noise:sigma=0.2+round:decimals=1`. | depends |

Prediction poisoning [7] and adaptive misinformation [13] are natural extensions; the `Defense.apply(probs, images)` interface was designed so they can be added without touching the API.

## 5. Detection (`detection.py`)

* **PradaDetector** [5]: for each query, the predicted class is computed and the L2 distance to the nearest earlier query of the same class is stored. Benign traffic yields roughly normally distributed distances; coverage-maximising or synthetic traffic does not. The detector reports the Shapiro-Wilk `W` statistic [16] and raises an alarm when `W < threshold`. In blocking mode it raises `ExtractionAlarm` inside `PredictionAPI.query`, and the request is refused.
* **DiversityMonitor**: a model-free heuristic. It computes the mean nearest-neighbour distance of a client's queries and divides it by the same quantity on equally sized samples of reference benign traffic. Core-set attackers spread their queries out on purpose, so their ratio rises above 1.

Thresholds must be calibrated on real benign traffic. The defaults (0.93 and 1.15) were chosen on the digits dataset only.

## 6. Metrics (`metrics.py`)

Let `p` (victim) and `q` (student) be probability matrices on the hidden test set.

* **Label agreement** `LA = mean[argmax p = argmax q]`.
* **Probability agreement** `PA = 1 − mean JSD(p, q) / ln 2`. JSD is the Jensen-Shannon divergence [15], bounded by `ln 2`, so `PA ∈ [0, 1]`.
* **Attack score** `0.8·LA + 0.2·PA`.
* **Label error rate** `LER`: the fraction of honest test queries whose served label differs from the clean one.
* **Service quality** `SQ = 0.7·(1 − LER) + 0.3·PA(clean, served)`.
* **Suppression**: relative drop of LA (hard) and PA (soft) caused by the defense, clipped to `[0, 1]`.
* **Defense score** `0.75·(0.8·hard + 0.2·soft) + 0.25·SQ`. It is set to 0 if `LER` exceeds the 10% budget.

## References

1. F. Tramèr, F. Zhang, A. Juels, M. K. Reiter, T. Ristenpart. *Stealing Machine Learning Models via Prediction APIs.* USENIX Security, 2016.
2. G. Hinton, O. Vinyals, J. Dean. *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531, 2015.
3. N. Papernot, P. McDaniel, I. Goodfellow, S. Jha, Z. B. Celik, A. Swami. *Practical Black-Box Attacks against Machine Learning.* ACM AsiaCCS, 2017.
4. T. Orekondy, B. Schiele, M. Fritz. *Knockoff Nets: Stealing Functionality of Black-Box Models.* CVPR, 2019.
5. M. Juuti, S. Szyller, S. Marchal, N. Asokan. *PRADA: Protecting Against DNN Model Stealing Attacks.* IEEE EuroS&P, 2019.
6. T. Lee, B. Edwards, I. Molloy, D. Su. *Defending Against Neural Network Model Stealing Attacks Using Deceptive Perturbations.* IEEE S&P Workshops (DLS), 2019.
7. T. Orekondy, B. Schiele, M. Fritz. *Prediction Poisoning: Towards Defenses Against DNN Model Stealing Attacks.* ICLR, 2020.
8. O. Sener, S. Savarese. *Active Learning for Convolutional Neural Networks: A Core-Set Approach.* ICLR, 2018.
9. D.-H. Lee. *Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks.* ICML Workshop on Challenges in Representation Learning, 2013.
10. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML, 2017.
11. M. Jagielski, N. Carlini, D. Berthelot, A. Kurakin, N. Papernot. *High Accuracy and High Fidelity Extraction of Neural Networks.* USENIX Security, 2020.
12. S. Pal, Y. Gupta, A. Shukla, A. Kanade, S. Shevade, V. Ganapathy. *ActiveThief: Model Extraction Using Active Learning and Unannotated Public Data.* AAAI, 2020.
13. S. Kariyappa, M. K. Qureshi. *Defending Against Model Stealing Attacks with Adaptive Misinformation.* CVPR, 2020.
14. J.-B. Truong, P. Maini, R. J. Walls, N. Papernot. *Data-Free Model Extraction.* CVPR, 2021.
15. J. Lin. *Divergence Measures Based on the Shannon Entropy.* IEEE Transactions on Information Theory, 37(1), 1991.
16. S. S. Shapiro, M. B. Wilk. *An Analysis of Variance Test for Normality (Complete Samples).* Biometrika, 52(3–4), 1965.
17. Q. Xie, M.-T. Luong, E. Hovy, Q. V. Le. *Self-Training with Noisy Student Improves ImageNet Classification.* CVPR, 2020.
18. T. F. Gonzalez. *Clustering to Minimize the Maximum Intercluster Distance.* Theoretical Computer Science, 38, 1985.
19. Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. *Gradient-Based Learning Applied to Document Recognition.* Proceedings of the IEEE, 86(11), 1998.
20. E. Alpaydin, C. Kaynak. *Optical Recognition of Handwritten Digits.* UCI Machine Learning Repository, 1998.
