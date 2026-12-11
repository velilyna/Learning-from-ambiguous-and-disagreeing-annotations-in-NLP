# Learning from Ambiguous and Disagreeing Annotations in NLP

Training data for NLP is usually labelled by several people, and their answers are then reduced to a single "correct" label by majority vote. In subjective tasks such as sentiment analysis, however, people often disagree. The majority label then hides that an example is ambiguous: a sentence that three of five annotators called "positive" and two called "negative" looks to the model exactly like one all five agreed on.

In this project we study how annotator disagreement affects the training and evaluation of models, and whether taking label uncertainty into account gives an advantage.

**Report:** [Report.pdf](Report.pdf)
**Code:** [project17.ipynb](project17.ipynb) &nbsp; [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/velilyna/Learning-from-ambiguous-and-disagreeing-annotations-in-NLP/blob/main/project17.ipynb)

## Research questions

**RQ1. Does training on soft labels give an advantage over training on the majority vote?**

- **H1a.** Taking annotator disagreement into account improves classification quality (accuracy, macro-F1).
- **H1b.** The soft model better conveys human uncertainty: its probabilities are closer to the vote distribution (JSD, KL, soft cross-entropy), and its confidence better matches its actual accuracy (ECE).
- **H1c.** A model trained with ambiguous examples kept (annotator agreement 3/5 or lower) works better than a model whose training set excludes them (separately for hard models: A and B, and for soft models: E and D).

**RQ2. Is model uncertainty related to annotator disagreement?**

- **H2a.** The entropy of model predictions correlates positively with the entropy of the vote distribution (Spearman's ρ > 0).
- **H2b.** The correlation between model entropy and vote entropy is higher for the soft model than for the hard model.

**RQ3\*. Do LLM annotators reproduce the distribution of human disagreement?**

- **H3.** Different LLMs agree with humans on unambiguous examples and disagree with each other on the same examples as humans do: the entropy of LLM votes correlates positively with the entropy of annotator votes.

## Data

[DynaSent v1.1](https://github.com/cgpotts/dynasent) (Potts et al., 2021) is an English sentiment classification dataset: 121,634 sentences from Yelp reviews and from the Dynabench platform. Each sentence was labelled independently by five annotators (positive, negative, neutral or mixed), and the full vote distribution is kept in the data. The notebook downloads the dataset itself; it is not stored in this repository.

We use four sets:

| Set | Examples | Role |
|---|---|---|
| Train | 103,954 | training the models |
| Dev | 4,320 | quality check after each training epoch |
| Test | 4,320 | final evaluation on unambiguous examples (agreement 4/5 and 5/5) |
| Held-out | 9,040 | final evaluation on all agreement levels, main test of the hypotheses |

## Training

In all experiments we fine-tune the pretrained RoBERTa-base model with a linear head for three classes (positive, negative, neutral). All training variants start from the same weights and are trained with the same loss: cross-entropy with a target distribution q.

| Training variant | Description | Target labels q |
|---|---|---|
| A: hard | Hard model trained on examples with a majority label (agreement ≥ 3/5) | majority label (one-hot) |
| B: hard, agreement ≥ 4/5 | Hard model trained only on unambiguous examples; ambiguous examples (3/5) removed | majority label (one-hot) |
| C: hard + label smoothing | Hard model with label smoothing: 10% of the probability is spread evenly over all classes (≈ 0.93 / 0.03 / 0.03), ignoring human votes | majority label smoothed with ε = 0.1 |
| D: soft | Soft model trained on the annotator vote distribution, on the same examples as A | vote distribution |
| E: soft, all data | Soft model trained on all examples, including mixed and examples without a majority | vote distribution |

## Results

Mean over three seeds, held-out (all agreement levels). Detailed tables, figures and bootstrap results are in the report and in `outputs/tables/`.

- **H1a — not confirmed.** Soft labels do not change classification quality: accuracy A 0.808, D 0.806, the difference is within noise.
- **H1b — partly confirmed.** The soft model's predictions are closer to human votes (JSD A 0.132 → D 0.102), and the gain grows with the ambiguity of the example. Calibration with respect to the majority label is worse (ECE A 0.052, D 0.080).
- **H1c — confirmed for hard models.** Ambiguous examples (3/5) are useful: removing them worsens all metrics of the hard model, even on unambiguous examples.
- **H2a — confirmed.** The uncertainty of all models is related to human disagreement: Spearman's ρ ≈ 0.39–0.45.
- **H2b — confirmed, the effect is small.** The relation is stronger for the soft model: ρ A 0.392, D 0.421 (Δρ = +0.028, 95% CI [+0.022; +0.035]).
- **H3 — confirmed.** An ensemble of five LLMs, without any training, reproduces human disagreement (ρ = 0.382) and on ambiguous 3/5 examples agrees with humans more often than the fine-tuned models (accuracy 0.721 vs 0.664 for A and 0.650 for D).

Limitations: the experiments use one dataset and one architecture (RoBERTa-base); the LLMs may have seen DynaSent during training.

## How to reproduce

### Quick: from saved predictions (≈ a few minutes)

1. Click **Open in Colab** above.
2. Runtime → Run all.

The first cell clones this repository, the second installs `requirements.txt`. Predictions of all 15 runs are in `outputs/preds/`, so training is skipped and all tables and figures are rebuilt from them.

Locally:

```bash
git clone https://github.com/velilyna/Learning-from-ambiguous-and-disagreeing-annotations-in-NLP.git
cd Learning-from-ambiguous-and-disagreeing-annotations-in-NLP
pip install -r requirements.txt
jupyter notebook project17.ipynb      # Run all
```

### Full: retrain all models (≈ 5 h on a T4 GPU)

Delete `outputs/preds/` and `outputs/logs/`, select a GPU runtime and run all cells. Runs that already have predictions are skipped, so training can be resumed after a disconnect. Settings (variants, seeds, hyperparameters) are in the first settings cell.

## Repository structure

```
project17.ipynb          all code: data, training, evaluation, figures
requirements.txt         library versions used in the experiments
Report.pdf               report
outputs/
  preds/                 predicted probabilities on dev, test and held-out, one file per run
  logs/                  training history
  tables/                result tables (CSV)
  figures/               figures (PNG)
  llm/                   LLM inputs, instruction, key with human votes; votes/ — LLM answers
```

## Use of AI

Claude (Anthropic) was used to help write and debug the code.

## References

Potts C., Wu Z., Geiger A., Kiela D. DynaSent: A Dynamic Benchmark for Sentiment Analysis // Proceedings of ACL-IJCNLP 2021. P. 2388–2404.
