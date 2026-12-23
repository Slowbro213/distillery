# The bundle

A bundle is a folder with everything needed to classify a photo: no teacher, no prompts, no service.
This page is the whole interface. `browser/distillery.js` implements it in about 250 lines and can be copied.

| File | What it is for |
| --- | --- |
| `manifest.json` | Names the release, classes, tensors, versions, and the size and SHA-256 of every other file |
| `model.onnx` | The student. Input `pixels`, output `logits`, batch of one |
| `model-int8.onnx` | Only present when a smaller version passed the same checks |
| `preprocess.json` | How a photo becomes `pixels`. Every step, in order |
| `decision.json` | How `logits` become a class ID or `unknown` |
| `fixtures/` | Photos with expected answers, credits and tolerances |
| `metrics.json`, `MODEL_CARD.md` | What was measured, what was not, and where everything came from |

JSON Schemas are in [`schemas/`](../schemas). A test fails if they drift from the code.

## Using one in a page

```js
import * as ort from "./onnxruntime-web/dist/ort.wasm.min.mjs";
import { openBundle } from "./distillery.js";

const bundle = await openBundle("/models/possessions-v1/", ort);   // checks digests and the contract
const answer = await bundle.classify(file);                         // File, Blob, canvas or image
if (answer.decision === "unknown") puzzled(answer.reason);          // "tie" | "background" | "below_threshold"
else wear(answer.decision);                                         // "mug", "cat", ...
```

- Map art and copy by **class ID**, never by position. IDs keep their meaning across releases.
- `unknown` is a decision, not a class. If the bundle has a `__background__` output, winning it also means `unknown`.
- `answer.probabilities` are not calibrated. Show them as scores, not as confidence.
- Three errors mean different things: `InvalidBundle` (do not use this release), `UnreadableImage` (ask for
  another picture) and `InvalidOutput` (a fault). None of them is `unknown`.
- `openBundle` accepts an `AbortSignal`. Call `bundle.close()` when leaving.
- Keep the files of a release together. Never mix a model with another release's `decision.json`.

## The exact transform

1. Decode the first frame. Ignore any embedded colour profile.
2. Turn it upright using the EXIF orientation.
3. Put transparent pixels over white.
4. Crop the largest centred square. Offsets round down.
5. Resize rows, then columns, with a triangle filter that widens when shrinking. Do not round in between.
   A canvas `drawImage` resize differs between browsers, so the code does this itself.
6. Divide by 255, subtract `mean`, divide by `std`.
7. Lay out as `[1, 3, size, size]`, float32, red first.

The model only sees the centred square. A viewfinder should show that square, so people know what counts.

## The decision

`p = softmax(logits)`. The candidate is the best class other than `__background__`. Its score is `p` (rule
`probability`) or its lead over every other output (rule `margin`). Answer `unknown` if first place is tied, if
`__background__` wins, or if the score is below `threshold`. A value that is not finite is an error.

## Checking one

```sh
distillery validate releases/possessions-v1      # digests, contract, and every fixture in Python
node browser/check.mjs releases/possessions-v1   # the same fixtures in Firefox, plus damaged copies
node browser/serve.mjs releases/possessions-v1   # try your own photos at http://localhost:8080
```

`check.mjs` serves the page with a policy of this origin only plus `'wasm-unsafe-eval'`. That is the one
permission a strict website has to add. It runs on one thread, so no cross-origin isolation headers are needed.

Known differences: browsers and Pillow may decode a JPEG a level or two apart, and CMYK photos can differ more.
The tolerances in `fixtures/index.json` cover JPEG and transparency. Decisions must match exactly.
