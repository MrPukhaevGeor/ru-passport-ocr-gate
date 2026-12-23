# OCR post-processing and selective document acceptance

A CPU-only prototype for checking OCR results against field consistency rules and estimating the risk of extraction errors. It emits ten fields for accepted documents and an accept/reject decision.

## Approach

The pipeline combines normalization, consistency checks, dictionary-based rules and a logistic regression risk model. Evaluation uses repeated stratified out-of-fold predictions on the development data. See [REPORT.md](REPORT.md) for the experimental design, ablation results and failure analysis.

The main trade-off is reliability versus coverage: the most conservative operating point accepted almost no documents in the reported out-of-fold experiments. Zero observed errors at such a point is not evidence that the method is reliable at useful coverage. No labelled test-set performance is claimed.

## Setup

Python 3.12; CPU inference and no network at runtime.

```bash
python -m pip install -r requirements.txt
python postprocess.py data/test_predictions.jsonl answers.jsonl
```

The optional `--reasons reasons.jsonl` argument writes rejection explanations.

## Reproducing the development evaluation

```bash
python tools/eval_ext.py --select
python tools/train.py
python -m pytest -q tests
```

Use only authorized or synthetic data; do not commit real identity documents or personal information. The public subdivision reference data and derivatives are distributed under CC BY-SA 4.0 as described in the original project documentation.
