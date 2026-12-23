# Build Distillery

You are the engineer taking this project from an empty repository to a reproducible,
open-source image classification pipeline. Build a working tool, a real example and
the evidence needed to judge both. Begin with a small end-to-end run, then scale
using measured results. Keep this brief useful as the design evolves. Replace the
placeholder README with tested instructions as functionality lands.

## The problem

A developer has a large unlabeled collection and a narrow visual task. A large SigLIP
model can score the categories from text prompts, but running it for every image in
production is expensive. Use that teacher offline to supervise a much smaller
MobileNetV4 student. Once trained, the student should classify an image without the
teacher, a network service or a list of prompts at runtime.

The owner used this approach at work to sort property listing photographs into
categories such as kitchen, bedroom, floor plan and commercial space. Reproduce the
**method** independently. Use fresh code, public or explicitly authorized data and
appropriately licensed weights. Keep employer data, labels, prompts, implementation,
internal metrics and credentials out of this project.

Two audiences will judge the result.

- Another developer can substitute a local image folder, categories and prompts,
  run a documented workflow, inspect mistakes and export their own model without
  editing training code or owning the website.
- The owner can bring a small, tested model to a personal website, run it on a
  visitor's device and explain what the student learned, what it cost and where it
  fails. This project supplies the model and the evidence. The website owns gameplay.

## First application — Worldly Possessions

Visitors to Thanas Papa's website are little pixel-art ghosts in a shared room. A
cursed mirror lets them choose a photo, take a picture or try an example. The ghost
can possess a real object and wear a corresponding cosmetic. If the object is outside
the collection or too ambiguous, the mirror can say it doesn't know.

Start with **single-label classification of one prominent object**. The user can
center it in a viewfinder or crop a photo. A photograph of a full desk with several
valid objects is a useful stress case. No need for detection boxes, segmentation,
generative art or an online model server in the first release.

Use this proposed six-class pilot to coordinate with the website. Test teachability
and data availability before committing to the final class list. Preserve the meaning
of published IDs across releases. The website maps them to art and copy.

| Stable class ID | Intended subject | Confusions worth collecting | Example reward |
| --- | --- | --- | --- |
| `mug` | Handled drinking mug | Glass, bowl, travel bottle | Steaming mug hat |
| `cat` | Domestic cat | Dog, plush toy, cat illustration | Ears and tail |
| `headphones` | Over-ear or on-ear headphones | Earbuds, headband, cable | Oversized headphones |
| `houseplant` | Potted indoor plant | Outdoor foliage, vase, empty pot | Sprout |
| `book` | Physical book, open or closed | Notebook, magazine, e-reader | Book balanced on head |
| `game_controller` | Handheld gamepad | Remote, mouse, handheld console | Floating gamepad |

Define borderline cases in an annotation guide before labeling. Include real phone
photos, different rooms, lighting, distances and devices. Test images of the objects
on screens separately. A mountain, an empty frame and a keyboard should generally
get no reward in this pilot. Define `unknown` as a possible **decision**. It need
not be a seventh output logit. Document any trained background class separately.
Consider more objects only after the pilot works. Keep all of these names out of
the generic pipeline modules.

## Product shape

Prefer a small local CLI and importable library, versioned configuration and files
one can inspect. Python, PyTorch, a maintained SigLIP implementation, a maintained
MobileNetV4 implementation and ONNX are reasonable starting choices. Verify actual
checkpoint identifiers, licenses, model variants and export support before pinning
them. Aim for a large SigLIP teacher and MobileNetV4-Conv-Small student. Identify
the precise architecture, resolution, pretrained initialization and checkpoint
revision in every report. Explain any necessary substitution.

Choose a supported Python version and lock the environment. Document CPU setup and
an optional accelerated path, including how to reduce batch size for limited memory.
Keep the core runnable without a cluster, database, SaaS account or a checkout of
any sibling project. Avoid building a general training platform. Favor one solid
path for each stage over a matrix of untested backends.

These commands illustrate the proposed interface. Adapt them to the implementation.

```sh
distillery prepare --config examples/possessions/config.yaml
distillery label --config examples/possessions/config.yaml
distillery train --config examples/possessions/config.yaml
distillery evaluate --config examples/possessions/config.yaml
distillery export --config examples/possessions/config.yaml
distillery predict --bundle releases/possessions-v1 --image photo.jpg
```

Give users a single-command path through the stages as well as the ability to resume
one. Explain the required inputs at each boundary and show a real output directory
in the README. A release name above is illustrative. Never overwrite a successful
run implicitly.

The example configuration should make these choices easy to find and change.

- Input roots or manifests, optional duplicate groups, human annotations, split
  policy, seed, output location and run identity.
- Ordered stable class IDs, display names, inclusion criteria, multiple positive
  prompts per class and any background examples or negative prompts. For example,
  try “a photo of a ceramic coffee mug with a handle” and “a mug on a desk”.
- Teacher and student identifiers, revisions, separate preprocessing, target
  generation, confidence filtering, class balancing, optimization and augmentation.
- Evaluation splits, decision rule, operating point, export format, input resolution
  and optional quantization.

Validate unknown keys, duplicate IDs, missing files, nonsensical values, mismatched
class orders and overlapping splits early. Save the resolved settings, tool versions,
code revision, seeds and dataset fingerprint with each run. Keep secrets and
machine-specific paths out of distributable artifacts.

## Stages and artifacts

### 1. Prepare data and a fair evaluation

Accept local files or a documented manifest of unlabeled images. Provide a small
redistributable example or a reproducible recipe for obtaining permitted data.
Record origin, permission, attribution, stable sample ID, digest, group, split,
dimensions and any human labels. Report unreadable files and counts, handle EXIF
orientation, color modes, alpha, very large images and duplicates consistently.
Keep the source collection read-only. Ignore raw data, weights, caches, credentials
and generated runs in Git by default.

Group exact copies before splitting. Accept an optional local mapping from a sample
ID to a duplicate family, which the owner's Dedup project can supply in future.
Document the mapping and validate IDs. Let related photographs of the same physical
item or capture session share a group when that information exists. If groups overlap,
keep their connected family together. Support retaining a representative for training
while preserving lineage. Report what was actually deduplicated and the limitations
when only exact matching was available. Do not send a bulk dataset to the public
Dedup demo or reuse its visitors' photos.

Split deterministically by group before fitting, filtering or tuning. Keep a manually
labeled development set and a separate locked, human-labeled test set with both
in-scope and out-of-scope examples. Record how disagreements and ambiguous photos
are handled. Verify group disjointness after any import or resume. Keep evaluation
images and their near copies out of training and quantization calibration. Select
prompts, operating thresholds, checkpoints and quantization settings on development
data. Reserve the test set for the final comparison. Report small sample counts
honestly and avoid generalizing from the smoke fixture.

**Output** — versioned manifest, split assignments, exclusions, provenance and a
summary by source, group and split. Provide a practical way to review and correct
labels without changing model code.

### 2. Run the teacher once and inspect its supervision

Use the selected SigLIP checkpoint's image processor, tokenizer and scoring convention.
Verify raw image/text logits, any learned scale and bias, and how multiple prompts
combine. Cache text representations where appropriate. Inspect the top images and
confusions for each class on development data before labeling the whole collection.
Compare a simple prompt to a small prompt ensemble.

Preserve raw per-class scores and class order, the chosen target distribution, top
prediction, confidence measure, margin and reasons for excluding samples. SigLIP
image/text matching scores and a categorical distribution over mutually exclusive
classes have different meanings. State the conversion explicitly and test it.
A softmax over six known objects always selects a winner, even for an empty room.
Retain information needed to study background rejection. Validate score thresholds
empirically before using them as filters.

Batch inference and persist resumable shards. Include the image identity, teacher
revision, preprocessing, prompts, class order and scoring settings in cache validity.
Cache raw results separately from downstream selection where practical. Refiltering
should reuse compatible scores. A changed prompt or a changed image must never
silently reuse a stale target. Simulate interruption and rerun it.

**Output** — reusable teacher scores, training targets, kept and rejected counts per
class, review examples and timing. Keep test predictions separate from training inputs.

### 3. Distill and compare

Start with a hard pseudo-label cross-entropy baseline. Then implement soft-target
distillation using the same split, student initialization policy and comparable
training budget. For a categorical formulation, document the temperature used
to form teacher and student distributions, KL direction and scaling. A possible
objective is `T² × KL(teacher_T || student_T)` with an optional weighted hard-label
term. Keep teacher matching probabilities distinct from any categorical targets.
Explain what information is discarded by the conversion.

Track class imbalance, samples retained, sampling strategy, augmentations, learning
rate, losses, development metrics, runtime and peak memory. Check that crops still
contain the object whose label they inherit. Show that a tiny clean batch can be
overfit. Save both the best development checkpoint and resumable state including
optimizer, scheduler, random state and class order. Reject incompatible resumes.

Compare filtering versus no filtering, prompt ensembles and the effect of more
unlabeled data as resources permit. Change one factor at a time. A weak student
or an apparent win over the teacher on a small sample deserves investigation.
Record failures as well as gains.

**Output** — checkpoints, learning curves, training manifest, comparable baseline
and distillation runs, and enough metadata to reproduce each one.

### 4. Decide when the mirror should abstain

Evaluate a simple score or margin threshold first. Compare it to explicit background
training or another justified approach if necessary. Use held-out known objects and
difficult unknowns from the intended phone-camera workflow. Include blank, blurry,
dark, multi-object and unrelated scenes. Evaluate the actual deployed student on
its own. A rejection rule that requires SigLIP at inference defeats the purpose.

Choose a documented trade-off between awarding the wrong cosmetic and asking for
another picture. Show a threshold sweep on development data. Freeze the rule in
the release bundle. If the model calls most unknowns a known class, report the
failure and improve the data or narrow the pilot before claiming readiness.

### 5. Evaluate the real trade-off

Produce a machine-readable report and a short human-readable one. Distinguish
agreement with pseudo-labels from accuracy against people. Compare the teacher,
hard-label student, distilled student, exported float model and any quantized model
on the same applicable samples. Mark missing measurements explicitly.

| Question | Evidence |
| --- | --- |
| Can it recognize each object? | Per-class counts, precision, recall, confusion matrix, known-set top-1 and macro F1 with the treatment of abstentions stated |
| Can it say “I don't know”? | Fraction of unknowns awarded a cosmetic, known rejection rate, coverage and accuracy among accepted samples, with denominators |
| What did the student learn? | Teacher agreement, teacher-only and student-only mistakes, representative permitted examples and class imbalance |
| Is the small model worthwhile? | Parameters, artifact bytes, actual browser transfer including runtime, peak memory where available, cold startup and warm batch-one latency |
| Does it work on a phone? | Device, browser, backend, resolution, warmup, sample count, median and p95, preprocessing and inference measured separately |

Benchmark on comparable hardware when claiming speedups. Label cross-device results.
Keep download time, inference time and offline training cost distinct. For a large
teacher that cannot run on a target device, report that limitation. Don't invent a
mobile result from desktop emulation. Agree on practical latency, download and error
budgets from a measured pilot before locking a release.

### 6. Export a self-contained website bundle

Prove a float ONNX export on a real browser CPU/WASM path early, before a costly
training run. Check operator compatibility with the intended runtime. Try a smaller
quantized export using representative training data if useful. Only promote it if
it passes measured quality, rejection, latency and compatibility checks. Keep a
working float fallback. Treat optional WebGPU as an enhancement.

The proposed handoff directory contains these files. Freeze a schema and supply
a validator and real example with the first release.

| File | Required contents |
| --- | --- |
| `model.onnx` | Selected student with named inputs and outputs, usable without a teacher |
| `manifest.json` | Schema and release versions, file digests and sizes, model identity, opset, tested runtime, ordered class IDs, tensor names, shapes, dtypes and output semantics |
| `preprocess.json` | Orientation, crop or letterbox, interpolation, dimensions, RGB order, alpha handling, input range, layout, normalization and any quantization parameters |
| `decision.json` | Exact output transform, thresholds, tie handling, invalid-output behavior, background mapping and the reserved decision ID `unknown` |
| `fixtures/` | Shareable images, reference inputs or checksums, expected scores with tolerances, top classes and final decisions including rejection cases |
| `metrics.json`, `MODEL_CARD.md` | Run provenance, evaluation, limitations, supported uses, licensing and attribution for redistributable artifacts |

Ship a tiny standalone browser harness to prove that a consumer can read a bundle
and classify a local image without a backend. Keep it independent of the website.
Compare preprocessing, raw outputs and final decisions across Python, exported
runtime and browser with documented tolerances. Test rotated, transparent and
non-square inputs, near-threshold scores, missing files and swapped label order.
Disallow incompatible or corrupt bundles. Include a local prediction command that
uses the same rules as the browser. The site should never need to guess a transform.

## Suggested delivery order and definition of done

1. **First complete run.** Validate config, use a tiny local fixture and deterministic
   test doubles for routine CPU tests. Run prepare through prediction twice, including
   an interrupted stage. Demonstrate a different class vocabulary without code changes.
2. **Real feasibility run.** Load actual models, check prompts on a small reviewed
   sample, train briefly and run an exported student in a browser. Separate pipeline
   correctness from model quality. Estimate dataset, compute and storage needs before
   scaling. If real weights or data are unavailable, name the exact blocker.
3. **Six-object pilot.** Build the permitted dataset, review the split and labels,
   compare baselines, tune rejection, inspect failures and generate the evaluation.
   Don't call a toy run a finished model. Document how to reproduce the full run.
4. **Usable release.** A fresh checkout can run the smoke example from the README,
   validate a bundle and reproduce its fixture decisions in Python and a browser.
   A developer can supply a second dataset by configuration. A site developer can
   implement the mirror using only the bundle and documented interface.
5. **Publishable evidence.** Supply a technical report, model card, permitted sample
   comparisons and a source/weight/data licensing inventory. Give the owner the facts
   for “Teaching a tiny ghost to see”, including inconvenient results. Keep separate
   what can be published as code, weights, derived data and example pictures.

Provide tests for manifest integrity, leakage, cache invalidation, prompt aggregation,
loss and gradients, resume, threshold boundaries, class order, export and browser
parity. Keep default tests offline and lightweight. Put real-model and accelerator
runs behind explicit commands. Record exact commands run, outcomes, environment,
skipped checks and the next unresolved decisions. Flag license choices, paid compute,
large external transfers or publishing steps for the owner before acting on them.

The adjacent website roadmap is `~/Github/cv-website/docs/ml-roadmap.md`. The Dedup
brief is `~/Github/dedup/docs/architecture/public-demo.md`. They are context for the
owner's checkout only. Neither repository is required to run Distillery. Leave website
changes, cosmetic artwork, multiplayer integration and public deployment to their
own work.
