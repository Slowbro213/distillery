# Design

The full brief is in [`BUILD_PROMPT.md`](../BUILD_PROMPT.md). This page records what was decided and why.

## Shape

One Python package, one YAML file per task, one folder per run. Each stage reads the previous one's folder and
leaves a receipt (`stage.json`) with its inputs, environment, summary and output digests.

```
photos ─ prepare ─ label ─ train ─ evaluate ─ export ─ bundle
          split     teacher  students  threshold   fixtures
```

| Module | Job |
| --- | --- |
| `config.py` | The settings and every early check |
| `prepare.py` | Decoding, copies, families, splits |
| `teacher.py`, `targets.py`, `label.py` | Embeddings, then logits, then targets |
| `student.py`, `train.py` | The small model, its loss, resuming, ONNX |
| `decision.py`, `metrics.py`, `evaluate.py`, `report.py` | Abstaining, counting, reporting |
| `bundle.py`, `export.py` | The contract with consumers. `bundle.py` never imports PyTorch |
| `review.py` | A local page to check labels |

Class names appear only in configuration. The tests run a second vocabulary through the same code.

## Decisions worth knowing

**Teacher, student and browser see the same square.** The teacher scores the centred square rather than the whole
photo. Otherwise a mug at the edge would give its label to a picture without one.

**Embeddings are cached, not scores.** They depend on the photo's bytes, the checkpoint, precision and
preprocessing, and the folder is named after all of those. Prompts are not part of it, so trying new ones takes seconds and a stale
target is impossible.

**Match and probability stay separate.** SigLIP says how well one text fits one photo, independently per text.
A softmax over six classes says which fits best, and always names a winner. Targets use the softmax. The absolute
match is kept beside it, because the softmax throws away the fact that nothing fits.

**Background is judged best against best.** The first version compared the average of a class's prompts with the best
of 39 background prompts. On dev photos that discarded 255 of 459 photos labelled as known objects, clear mugs and headphones
among them. The configuration now refuses that combination.

**A finished stage is never overwritten.** Changed inputs stop with a message. `--replace` moves the old result aside.

**Checkpoints are chosen by agreement with the teacher on dev photos.** Reviewing labels later therefore changes
the evaluation, not the training.

**The threshold is chosen on dev, then frozen.** It is the lowest one that keeps wrongly awarded unknowns within
`max_unknown_accept`. Labels come from a person if there is one, else the dataset, else the teacher, and the report counts each.

**Students are judged through their ONNX file.** The numbers describe what ships.

**Three kinds of evidence never mix.** A person's review, the dataset's published labels and agreement with the
teacher each get their own table.

## Left out on purpose

No plugin system, no distributed training, no experiment tracker, no WebGPU path, and one exporter. Near-duplicate
detection is an optional `id,group` CSV from any other tool, such as Dedup.
