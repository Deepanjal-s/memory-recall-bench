# memory-recall-bench v0.7.0

Use `--recent-share` to adjust the recent window and `--max-hits` to cap ranked hits in `mrb run`, `mrb check`, and `mrb report`.

`mrb tune contexts` exports contexts at different hit caps for your own reader. After grading the reader's answers, run `mrb tune score` to compare the caps with paired sign tests and get a smallest-cap recommendation.

In the LongMemEval_s precision-packing experiment, the tested reader scored 66.2% with the top five re-ranked hits and 62.0% with the full 8k context, while the full context retained more evidence. The experiment used one reader model. The results also cover on-device re-ranking and recent-window packing. [Benchmark results](results/README.md)
