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
  over (candidate, alpha). To fit one T4, screening trains on **LDM and LaMa** only (6 of the 9 cells we lead), so the
  Pluralistic- and Repaint-P2-trained rows are untouched by selection. The valid splits of unseen generators are a mild form of target information; it is the
  same for every candidate.
* **Confirmation** uses the **test** splits with seeds 42, 43 and 44 for the baseline and the selected method.
* Early-stopped models (300, 600 steps) are scored as a control: a method that only wins by adapting less should be
  matched by just training less.

## Screening result (valid splits, seed 42, LDM- and LaMa-trained rows)

Unseen-generator mean IoU, percent. `alpha` is the blend (1 = the trained model).

| Candidate | alpha 0.5 | 0.75 | 1 |
|---|---:|---:|---:|
| plain `dino_lora` | 53.1 | 53.9 | 51.6 (baseline) |
| + relative-context side path | 51.6 | 51.0 | 49.6 |
| + DSU (LDM row only, then dropped) | 51.2 | 50.1 | 47.3 |
| + pseudo-fakes, share 0.25 | 54.0 | **55.2** | 50.6 |
| + pseudo-fakes, share 0.5 | 53.2 | 54.2 | 48.7 |
| control: plain real faces, empty mask | 45.4 | 39.2 | 31.0 |

The DSU row is the LDM row alone, so compare it with the plain LDM-row values (56.5 / 58.4 / 57.6). The combination of
pseudo-fakes and the side path was not run once the side path lost on the LaMa row. **Selected: pseudo-fakes at share
0.25, alpha 0.75.** Plain LoRA stopped at 300 or 600 steps scored 51.0 and 51.4, so training less does not explain it.
