# Distillery

Train a small image classifier from a large vision-language model and a pile of unlabeled photos.

You write down categories and a few text prompts. A large SigLIP 2 model scores your photos against them once,
offline. A MobileNetV4 student about 400 times smaller learns from those scores, and then runs alone: no teacher, no
prompts, no network. It ships as a folder with the model, the exact preprocessing, the rule for saying
“I don't know”, and test photos with expected answers.

The first application is **Worldly Possessions**: somebody shows a ghost a real object, and a model in their
browser decides what the ghost can wear. The pipeline knows nothing about ghosts or mugs. Those live in
[`examples/possessions`](examples/possessions).

## What came out

The six-object model, `possessions-v1`, on 1,616 test photos by photographers it never saw:

| | Teacher | Student |
| --- | --- | --- |
| Parameters | 1.1 billion | 2.5 million |
| File | 4.5 GB | 10 MB, or 2.8 MB as int8 |
| One photo, same desktop processor | 2.0 s | 0.9 ms |
| One photo in Firefox, WebAssembly, one thread | too large | 17 ms, plus 9 ms to prepare it |
| Right object, if it must pick one of six | 91.9% | 86.2% |
| Unrelated photos wrongly given an object | 2.3% | 5.1% |
| Labelled objects recognized and accepted | 63.7% | 54.4% |

The last three rows use labels published with Open Images, which name things that appear somewhere in a photo rather than its main subject.
**One person has reviewed 300 of the test photos**, blind, and agreed with 249 of the 270 published labels among them. By those answers the int8
student picks the right object for 92.7% and recognizes and accepts 55.6%, close to the 86.5% and 55.5% it gets by the published labels.
On a phone, only the speed was measured.
Rabbits are often mistaken for cats, by both models. The [report](docs/report.md) has the rest.

The trained model is not in this repository. [Rebuild it](#rebuild-the-six-object-model) with the commands below.

## Try it offline

This uses drawn pictures and stand-in models. It proves the pipeline, not the quality of a model.

```sh
uv sync --extra cpu            # Python 3.12. On NixOS, run nix-shell first
source .venv/bin/activate
python examples/toy/make_photos.py data/toy
distillery run --config examples/toy/config.yaml --release toy-v1
distillery validate releases/toy-v1
distillery predict --bundle releases/toy-v1 --image data/toy/red-059.png
```

Run it again and every finished stage is skipped. To see the same bundle in a browser (Node 22 and Firefox):

```sh
npm ci --prefix browser
node browser/check.mjs releases/toy-v1     # automated comparison with Python
node browser/serve.mjs releases/toy-v1     # http://localhost:8080
```

## Use your own categories

Copy [`examples/possessions/config.yaml`](examples/possessions/config.yaml) and change four things:

```yaml
run: rooms
classes:
  - id: kitchen                    # stable, never reused for something else
    name: Kitchen
    include: A room for cooking    # shown to whoever reviews labels
    prompts: [a photo of a kitchen, a kitchen with cabinets and a stove]
  - id: bedroom
    ...
background_prompts: [a photo of a street, a floor plan]   # what your photos show when they show neither
data:
  images: [/path/to/photos]        # searched recursively, never modified
split: {policy: hash, dev: 0.15, test: 0.15}
```

Then go one stage at a time the first time:

| Command | What it does | Look at |
| --- | --- | --- |
| `distillery check` | Validates the configuration | The message |
| `distillery prepare` | Reads photos, finds copies, splits by family | `prepare/summary.json`, `excluded.jsonl` |
| `distillery probe` | Tries your prompts on dev photos only | `probe/*.jpg`. Fix prompts here, it takes seconds |
| `distillery label` | Scores every photo with the teacher | `label/sheets/` |
| `distillery review` | Opens a local page to confirm or correct labels | Your answers, in the CSV at `data.annotations` |
| `distillery train` | Trains each student under `students` | `train/<name>/history.json` |
| `distillery evaluate` | Chooses the threshold on dev, measures on test | `evaluate/report.md`, `evaluate/sheets/` |
| `distillery export` | Writes the bundle | `releases/<name>/MODEL_CARD.md` |

All take `--config FILE`. `distillery run` does the lot except `probe` and `review`, and picks up where it stopped. `--set train.epochs=5`
overrides one setting. A finished result is never overwritten: use a new `run` name, or `--replace` to set the old one aside.

**Photos with known origin.** A folder is enough to start. A CSV under `data.manifests` can also carry `split`,
`group`, `license`, `author`, `origin` and any labels you already have (`reference_label`, with `reference_source`
saying who made them). Photos sharing a `group` never end up on both sides of a split.

**Near-duplicates.** Only identical files and pixels are found here. Any other tool can supply a CSV with `id,group`
as `data.duplicate_groups`.

**Reviewing.** `distillery review` shows the teacher's answer and saves yours after every key press. It takes turns between classes, so
a few hundred photos already help: try `--split test --limit 300`. `--blind` hides the teacher's answer. Afterwards run
`distillery evaluate --replace` and export under a new release name. Training is not affected.

## What a run leaves behind

```
runs/possessions/
  config.resolved.json            every setting, defaults included
  prepare/   manifest.jsonl  excluded.jsonl  summary.json  roots.json (local paths, do not share)
  label/     scores-{train,dev,test}.npz  targets-*.jsonl  sheets/
  train/     distilled/  hard/  threshold_only/
               best.pt  model.onnx  model-int8.onnx  history.json  training-ids.json
  evaluate/  report.md  metrics.json  sweep.json  operating-points.json  predictions-*.jsonl  sheets/
```

Each stage folder also has `stage.json`: inputs, library versions, code revision, timing and output digests.

## Hardware

| | Command | Notes |
| --- | --- | --- |
| Processor only | `uv sync --extra cpu` | Everything works. The teacher takes seconds per photo, so use a smaller one or fewer photos |
| NVIDIA GPU | `uv sync --extra cuda` | CUDA 12.8 build. Used automatically; force it with `device: cuda` |
| Only running bundles | `uv sync` | No PyTorch. Enough for `validate` and `predict` |

If memory runs out, lower `teacher.batch_size` first, then `train.batch_size`. Neither changes the cached
scores' validity. The teacher needs about 4.5 GB of disk and, in half precision, about 3 GB of GPU memory at batch 16.

## Rebuild the six-object model

```sh
python scripts/fetch_openimages.py index    --spec examples/possessions/openimages.yaml --out data/possessions
python scripts/fetch_openimages.py download --spec examples/possessions/openimages.yaml --out data/possessions
distillery run --config examples/possessions/config.yaml --release possessions-v1
```

To score a run by the owner's labels too, copy `examples/possessions/annotations-test.csv` to `data/possessions/annotations.csv`
and run `distillery evaluate --config examples/possessions/config.yaml --replace`. Reports then judge by those labels first. They cover 300 test photos.

The first step reads about 5 GB of public label files and keeps 0.8 GB. The second downloads about 4 GB of photos with their
author and licence. The teacher is another 4.5 GB. Photos disappear from the source over time, so counts will differ slightly.

## More

- [Bundle interface](docs/bundle.md), for whoever puts a model on a page
- [Design and decisions](docs/design.md)
- [Technical report](docs/report.md), inconvenient results included
- [What may be shared](docs/licensing.md)
- [Annotation guide](examples/possessions/ANNOTATION.md) for the six objects

## Development

```sh
uv sync --extra cpu && pytest -n auto   # offline, about 20 seconds
pytest -m real                          # with the downloaded checkpoints
pytest -m browser                       # Firefox and Node
```

Apache-2.0 for the code. Photos and weights have their own terms.
