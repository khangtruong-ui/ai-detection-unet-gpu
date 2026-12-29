# Dolos cross-generator: can LoRA with attachments beat plain `dino_lora`?

Follow-up to [the face-protocol report](face_protocol_headroom.md). Target: the Dolos metrics where the plain
`dino_lora` probe already leads the published methods, above all the **mean IoU over the 12 unseen-generator cells**
(42.6 against DeCLIP's 34.7). The bar to beat is now that probe itself.

## Protocol (fixed before any result)

* Same data, warm start, schedule and budget as the baseline: train on one generator (900 steps, batch 16, 384 px),
  score all four (masks at 256 px, threshold 0.5). Baseline and candidates run on the same GPU type.
* **Candidates** (`scripts/face/adapt.py`), each alone first: relative-context side path, DSU feature-statistics
  perturbation, self-inconsistency pseudo-fakes, and a blend of the trained weights back toward the warm start
  (`alpha` in 0.5, 0.75, 1).
* **Selection** uses the **valid** splits only (300 images per generator), seed 42: highest unseen-generator mean IoU
  over (candidate, alpha). The valid splits of unseen generators are a mild form of target information; it is the
  same for every candidate.
* **Confirmation** uses the **test** splits with seeds 42, 43 and 44 for the baseline and the selected method.
* Early-stopped models (300, 600 steps) are scored as a control: a method that only wins by adapting less should be
  matched by just training less.
