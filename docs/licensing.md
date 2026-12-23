# What may be shared, and under which terms

Code, weights, data and pictures have separate owners. This page keeps them apart. It is an inventory, not legal advice.

| Thing | Terms | In this repository? |
| --- | --- | --- |
| Distillery's code, schemas, docs, toy pictures | Apache-2.0 | Yes |
| SigLIP 2 teacher, `google/siglip2-so400m-patch14-384` | Apache-2.0, as stated on its model page | No, downloaded |
| MobileNetV4 starting weights, `timm/mobilenetv4_conv_small.e2400_r224_in1k` | Apache-2.0, as stated on its model page | No, downloaded |
| Trained student weights | Derived from the starting weights and trained on the photos below | No, `releases/` is ignored |
| Open Images V7 labels | CC BY 4.0, by Google | No, downloaded |
| Open Images V7 photos | Listed as CC BY 2.0, each by its own photographer | No, downloaded |
| Bundle fixtures | The same photos, resized, credited one by one in `MODEL_CARD.md` | Only inside a bundle |
| onnxruntime, onnxruntime-web | MIT | No, installed |

## Open points for the owner

1. **Starting weights.** They were pretrained on ImageNet-1k, whose images were collected for non-commercial
   research. The published weights are Apache-2.0, but whether that history matters for a given use is a judgement
   call. `student.pretrained: false` avoids the question at the cost of accuracy.
2. **Photo licences.** Open Images lists its photos as CC BY 2.0 and says it cannot guarantee each one. Photographers
   may have changed or removed them since. `data/possessions/manifest.csv` keeps author, licence and link per photo.
3. **Photos of people.** Some training photos show people. CC BY covers copyright, not privacy or publicity rights.
   Do not pick such photos as public fixtures.
4. **Publishing weights.** Nothing here publishes a model. That is a separate decision.

## Before publishing

| To publish | Needs |
| --- | --- |
| Code | Nothing further |
| A bundle | Points 1 and 2 accepted, fixture credits kept, model card included |
| Predictions or metrics | Credit Open Images; link photos rather than copying them |
| Example photos in an article | Per-photo credit and licence link, and a note that they were cropped or resized |
