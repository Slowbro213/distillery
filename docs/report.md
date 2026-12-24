# Teaching a tiny ghost to see: technical report

Run `possessions`, bundle `possessions-v1`, 23 December 2026. Every figure here comes from files the pipeline writes.

**In one paragraph.** A 1.1-billion-parameter SigLIP 2 model scored 9,773 unlabeled photos once, in five minutes on
a desktop GPU. A 2.5-million-parameter MobileNetV4 learned from those scores in two minutes. It is a 10 MB file, or
2.8 MB as int8, and needs 17 ms per photo in Firefox. It wrongly rewards about 1 in 20 unrelated photos by the public labels, or 1 in 11 by the teacher's. It misses
many real objects that are small, blurred or sideways. One person has since [labelled 300 of the
test photos](#what-a-person-said), and by those answers it does about as well as by the public labels.

## What the numbers can and cannot mean

There are three kinds of evidence, and they are never mixed.

| Evidence | Says | Limits |
| --- | --- | --- |
| Review | A person judged this photo | One person, 300 test photos, no dev photos. See [below](#what-a-person-said) |
| Public | Open Images' human-verified label | Says an object appears *somewhere*. Ours is about the one prominent object |
| Teacher | The student agrees with SigLIP 2 | SigLIP 2 has its own mistakes |

The public labels are weak for this task. The teacher rejects 353 of 987 test photos that carry one of our labels.
In the samples looked at, most rejections were sensible: people in front of a bookcase labelled `book`, earbuds labelled
`headphones`, a software box labelled `headphones`. When both name an object, they agree on 629 of 634. So read
“known, rejected” as an upper bound on the real miss rate, not as the miss rate.

### What a person said

On 2026-12-24, after everything else here was measured, the owner labelled 300 test photos with
`distillery review --split test --limit 300 --blind`. The answers are in
[annotations-test.csv](../examples/possessions/annotations-test.csv). Nothing was retrained, no threshold was changed,
and all other tables in this report still use the public labels.

270 of the photos also have a public label, and the owner agreed with 249 (92%). Of the other 21, 11 were labelled `book`
although the photo mainly shows something else.

The review shows about as many photos for each of the teacher's answers, so each photo is weighted by how common that
answer is among all 1,616 test photos. This is the int8 student, with 95% intervals from resampling the photos:

| | By the owner's answers | By the public labels |
| --- | --- | --- |
| Right object, if it must pick one of six | 92.7% (86–98) | 86.5% |
| Recognized and accepted | 55.6% (48–64) | 55.5% |

The two columns cover different photos: 300 on the left, the 1,501 with a public label on the right.

- **Books are a real weakness.** The student accepted 6 of the 35 photos in which the owner saw a book. The labels aren't
  the main reason for its poor result there.
- **Wrong awards stay uncertain.** The owner saw none of the six objects in 42 photos, and 5 of those were given one.
  That is too few for a useful rate.

## Data

Open Images V7, listed as CC BY 2.0, with author, licence and link kept for each photo. Labels chose *which* photos to
download. They were not used for training.

| | Listed | Kept | Photographers |
| --- | --- | --- | --- |
| Train, treated as unlabeled | 14,235 | 9,773 | 5,956 |
| Dev | 956 | 821 | 793 |
| Test | 1,616 | 1,616 | 1,470 |

- One photographer is one family. 4,597 train and dev photos were dropped because their photographer also appears in
  a more protected split. That costs a third of the training pool, and prevents the same cat being on both sides.
- 1,068 selected photos are no longer available at the source and were skipped.
- No exact copies were found. Near-copies by different uploaders were not looked for.
- `game_controller` is scarce: 184 training photos after labelling, against 952 for `mug`.
- These are Flickr photos, mostly older than today's phones. No photo was taken for this project.

## The teacher

`google/siglip2-so400m-patch14-384` at `e8e4872`, half precision, 34 photos per second on an RTX 5060, 2.8 GB of GPU
memory. Our scores match the checkpoint's own to within 0.15 logits, on a scale of about 110. It sees the centred square
of each photo, the same one the student and the browser see.

| Prompts, on 459 dev photos with a public label | Right class |
| --- | --- |
| First prompt only | 94.3% |
| Average of each class's prompts | 92.8% |
| Best of each class's prompts | 94.1% |

For choosing among six classes, one good prompt is as good as an ensemble. The ensemble accepts more: on
test, 63.7% of publicly labelled objects against 58.2% with one prompt each. It also awards more unknowns, 2.3% against 1.4%.

**A mistake worth telling.** The first version compared the *average* of a class's prompts with the *best* of 39 background
prompts. That is unfair, and 255 of 459 known dev photos were thrown away, clear mugs and headphones included. Contact
sheets showed it. Best against best, plus sharper prompts, cut that to 165, and the configuration now refuses the old combination.

**Absolute match is not usable as a filter here.** SigLIP's sigmoid gives 40% of the training photos the teacher keeps less than 1%; the median is 2%.
The background prompts do that job instead.

Of 9,773 training photos the teacher called 3,723 one of the six and 6,050 background.

## Students compared

MobileNetV4-Conv-Small at 224 pixels, starting from `timm/mobilenetv4_conv_small.e2400_r224_in1k` at `331fb80`. Same photos,
start, seed and 30 epochs, with one exception: `threshold_only` has no background output, so it can only train on the 3,723 photos the
teacher kept. Test photos, public labels, through ONNX.

**The test photos were not opened just once.** A first round of students was scored on them before tuning: `hard` accepted 55.9% and wrongly
awarded 13.6%, `distilled` without a background output 25.2% and 4.7%, and with one 45.5% and 10.7%. Learning rate, temperature, cropping,
class balance and the way checkpoints are picked were then chosen on dev photos. Still, knowing the first scores may have influenced what
was tried, so treat the figures below as slightly optimistic. Fresh test photos would settle it.

| Model | Right if forced to answer | Known: right and accepted | Unknown: wrongly awarded | Right when it answers |
| --- | --- | --- | --- | --- |
| Teacher | 91.9% (907/987) | 63.7% (629/987) | 2.3% (12/514) | 97.4% (629/646) |
| **`distilled`**, released | 86.2% (851/987) | 54.4% (537/987) | 5.1% (26/514) | 93.1% (537/577) |
| `distilled`, int8 | 86.5% (854/987) | 55.5% (548/987) | 4.5% (23/514) | 93.5% (548/586) |
| `hard`, teacher's top class only | 80.0% (790/987) | 56.8% (561/987) | 7.2% (37/514) | 89.3% (561/628) |
| `threshold_only`, no background output | 87.0% (859/987) | 40.9% (404/987) | 9.1% (47/514) | 88.6% (404/456) |

Against the teacher's own answers, `distilled` finds 76.3% (544/713) of the objects the teacher accepts and awards 9.3%
(84/903) of what the teacher calls background.

**Is soft better than hard, or lucky?** Three seeds each, same split:

| Test photos, public labels | Seeds 20261223, 2, 3 | Mean |
| --- | --- | --- |
| Right if forced to answer, `distilled` | 86.2, 87.1, 87.8 | **87.1%** |
| Right if forced to answer, `hard` | 80.0, 81.8, 83.1 | 81.6% |
| Unknown wrongly awarded, `distilled` | 5.1, 4.9, 3.1 | **4.3%** |
| Unknown wrongly awarded, `hard` | 7.2, 8.6, 7.6 | 7.8% |
| Known right and accepted, `distilled` | 54.4, 52.5, 55.8 | 54.2% |
| Known right and accepted, `hard` | 56.8, 55.6, 55.3 | 55.9% |

Every distilled run beats every hard run on the first two. On the third they are level. The released model is the first seed, chosen
before the other two were run.

**One change at a time**, one seed each, from `experiments.yaml`. The seeds above moved recognition by about 3 points and wrong
awards by about 2, so smaller differences mean little.

| Change | Training photos | Right if forced | Known: right and accepted | Unknown: wrongly awarded |
| --- | --- | --- | --- | --- |
| None | 9,773 | 86.2% | 54.4% | 5.1% |
| Drop photos where two classes compete | 9,719 | 87.0% | 55.4% | 5.2% |
| Half the photos | 4,882 | 86.7% | 51.5% | 5.8% |
| A quarter of the photos | 2,401 | 83.8% | 52.3% | 8.8% |
| Temperature 1 instead of 4 | 9,773 | 85.6% | 53.8% | 5.8% |
| Balance the classes while sampling | 9,773 | 87.6% | 59.9% | 6.4% |

- **More photos probably help with refusing.** Going from a quarter to all of them cut wrong awards from 8.8% to 5.1%. Half against all is
  within the noise.
- **Filtering hardly matters here.** The background prompts already remove the doubtful photos, so only 54 were left to drop.
- **Temperature hardly matters.** Tuning on dev agrees: 4 and 8 both scored 0.70. The learning rate mattered more, 0.70 at 0.0003 against
  0.62 at 0.001.
- **Balancing may have been the better choice.** It was rejected on dev, 0.70 against 0.75 on the tuning score, a gap close to noise. On
  test it recognizes more and awards slightly more by mistake. Switching now would be choosing on test photos. The next version should
  compare both with several seeds on dev.

## Saying “I don't know”

Six scores that sum to one always name a winner. With only a threshold, the student has to be almost certain before unknowns stop
getting through, and then it rejects most real objects too. Adding a seventh `__background__` output, trained on photos the teacher
rejects, made the largest difference among the students compared.

The rule was chosen on dev photos: award at most 10% of unknowns. The background output meets that by itself, so the frozen
threshold is 0. On test, 5.1% of publicly labelled unknowns get through. `sweep.json` has every threshold for a stricter choice.

Damaging test photos the student gets right as taken (75 photos):

| Photo | Still right | Says unknown | Wrong award |
| --- | --- | --- | --- |
| Dim light (25%) | 94.7% | 5.3% | 0.0% |
| Out of focus, blur of 1% of its width | 57.3% | 40.0% | 2.7% |
| On its side | 58.7% | 40.0% | 1.3% |
| Upside down | 56.0% | 41.3% | 2.7% |
| Object at a third of its size | 46.7% | 50.7% | 2.7% |
| Covered lens (3% brightness) | — | 96.0% | 4.0% |
| Blurred beyond recognition | — | 100% | 0.0% |
| Blank wall | — | 100% | 0.0% |

It mostly gives up rather than guessing wrong. “Hold it closer, and upright” is the right hint for the mirror to give.

## Where it fails

- **Rabbits become cats.** So do some foxes and small dogs. The teacher does this too: it called 20 of 92 rabbit photos in the
  training pool cats, because no prompt mentions rabbits. The student learned it faithfully.
- **Notebooks become books**, 21 of 96 in the training pool, for the same reason.
- **Books are the weakest class**: 24 of 198 publicly labelled ones accepted. Many of those photos show a person or a shelf, but
  not all. The teacher is loose here too: its own `book` answers include a cockpit and wedding rings lying on a page.
- **Some glasses, bottles and desserts become mugs.**

A rabbit prompt and a notebook prompt are the obvious next change. They were left out of this release on purpose: the problem was noticed on
test photos, and fixing it before reporting would have made the test meaningless. The training pool shows it independently, so the next
version can fix it honestly, ideally with fresh test photos.

## Cost and speed

| | Teacher, image side | Student | Student, int8 |
| --- | --- | --- | --- |
| Parameters | 1,136,008,498 with its text side | 2,501,991 | 2,501,991 |
| File | 4,544 MB | 10.0 MB | 2.8 MB |
| Ryzen 7 7800X3D, 4 threads, one photo | 2,017 ms, PyTorch | 0.9 ms, ONNX Runtime | 1.1 ms, ONNX Runtime |
| Firefox 162 on the same desktop, 1 thread, WebAssembly | too large | 17 ms, p95 19 ms | 19 ms, p95 20 ms |
| **Phone** | too large | **not measured** | **not measured** |

The runtimes differ, so the processor row shows the size of the gap, not a precise ratio. Preparing a photo adds 9 ms in Firefox.
Firefox rounds its clock to about a millisecond.

First visit, if the server compresses with gzip: runtime 3.8 MB plus model 9.3 MB, or 2.4 MB with int8. The runtime is the
part worth shrinking next. The harness's plain server sends them uncompressed: 14.9 MB and 10.0 MB.

**int8** saves 7 MB of download and no time. The first attempt used unsigned activations. Its decisions were right, but its raw outputs
drifted from Python's by up to 0.72 in Firefox, past the 0.6 set beforehand. With signed activations the largest drift is 0.54, inside the
limit but not by much, and every decision matches. The float model drifts by less than 0.00001 and stays the default. The limit for replaying
int8 in Python was raised from 0.35 to the same 0.6, expecting other processors to round differently. That has only been run on one processor.

Offline cost: 5 minutes of teacher time, 2 minutes per student, about 17 GB of downloads, no paid compute.

## Is it ready for the website?

As a prototype, yes: the contract, the browser code and the refusal of broken bundles are all tested. As something to call
finished, not yet. Still open:

1. A person reviewing dev photos and the rest of the test photos, then `distillery evaluate --replace` and a new export. Nothing needs retraining for that.
2. Real phone photos of the six objects, and of things that are not.
3. Speed and memory on a real phone.
4. Agreed limits for wrong awards, download size and delay. The 10% used here was a starting point.
5. The licence questions in [licensing.md](licensing.md), before publishing weights.

## Reproducing it

```sh
distillery run --config examples/possessions/config.yaml --release possessions-v1
node browser/check.mjs releases/possessions-v1 --json runs/possessions/browser.json
python scripts/benchmark.py --config examples/possessions/config.yaml --runs 6

# seeds 2 and 3: prepare, label, train and evaluate, each with
#   --set run=possessions-seed2 --set seed=2 --set export.quantize=false
#   --set 'students={distilled: {}, hard: {objective: hard}}'
# one change at a time: the same four stages with --config examples/possessions/experiments.yaml
```

The README has the download commands for the photos.

This ran on NixOS with Python 3.12, PyTorch 2.11 (CUDA 12.8), ONNX Runtime 1.32 and
onnxruntime-web 1.31.1. Repeating the training on the same machine gave identical test counts for the float students. Other GPUs may differ slightly.

**Checked:** 113 offline tests; 3 tests with the real teacher and student weights; the browser test; the released bundle replayed in Python and in
Firefox, 27 fixtures per model, including damaged bundles and swapped labels; the README quickstart from a fresh clone, processor only.

**Not checked:** accuracy against a person, any phone, Chrome or Safari, WebGPU, near-duplicate photos by different uploaders, photos taken with
today's phones, and training on a machine other than this one.
