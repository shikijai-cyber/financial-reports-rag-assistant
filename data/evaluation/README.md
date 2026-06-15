# Evaluation data

`gold_set.json` contains the benchmark questions.

Run the evaluator after setting up dependencies and adding an API key:

```bash
make eval
```

This regenerates:

- `evaluation_results.csv`
- optional `ragas_results.json` and `ragas_per_question.csv` if RAGAS is enabled

The previous single-strategy evaluation outputs were removed because the updated project now compares `baseline` and `enhanced` retrieval strategies.
