# Can an AI learn to debug a robot’s visual memory?

A robot saw a laptop, turned away, and walked across the room. To find it again, which old photo should it look at, and should it turn left or right **from where it stands now**?

We gave a coding model a working navigation program and a budget of 12 attempts to improve it. Across five runs, the model that revised its code using examples of its mistakes averaged **58.8 correct turns out of 120** in held-out rooms. Independent rewrites averaged **59.6**, and the starting program got **61**. We could trace individual fixes through several versions, but they did not add up to a reliable improvement on new routes.

This repository contains the main experiment and a smaller follow-up for the [CUHK-Shenzhen NLP final project, Track A5](https://nlp-course-cuhksz.github.io/final-project.html).

## Reproduce the numbers and replay traces

From the repository root, run these commands with Python 3.9 or newer. All five use only the Python standard library and saved/cached inputs. No model download or GPU is required.

```sh
python3 experiment3/src/analyze_results.py
python3 experiment3/src/replay_trace.py
python3 experiment4/audit.py
python3 experiment5/src/ceiling_audit.py
python3 experiment5/src/analyze_exp5.py
```

- `experiment3/src/analyze_results.py` checks dataset lock hashes (`dataset_lock.json`) and candidate source SHA-256 hashes, reconstructs the main table with cross-seed variance, overfitting gaps, cost-per-success metrics, room-cluster bootstrap intervals, and traces fixes back to their parent versions.
- `experiment3/src/replay_trace.py` replays any accepted revision chain (default: `B47`, `r00 -> r03 -> r07`) with model hypotheses, unified diffs, concrete fixed/broken held-out examples, and live verification via isolated `python3 -I -S execute.py` subprocesses. Run `--list` to inspect all 15 runs, `--run B11` to inspect another run, or `--verify-all` to live-verify all 120 questions across every revision in the chain.
- `experiment4/audit.py` checks image hashes, the four room splits, and the program selected at each attempt in the follow-up.
- `experiment5/src/ceiling_audit.py` computes the perceptual/geometric ceiling ruler (`v0 61 -> floor_geometry 63 -> calibrated_geometry 67 -> oracle_frame 69`) and the 180-proposal failure taxonomy for Study 3.
- `experiment5/src/analyze_exp5.py` verifies source hashes across all 145 new runs (1,740 proposals across `Qwen3-1.7B / 4B / 14B / 30B-A3B-FP8`) and reconstructs the multi-scale matrix, cost/compliance metrics, room-cluster 95% CIs, and 10-seed cross-scale guide-transfer tables.

Read the resulting [Study 3 main table](experiment3/results/main.csv), [Study 3 cost table](experiment3/results/cost.csv), [Study 4 follow-up curves](experiment4/transfer_curve.csv), and [Study 5 multi-scale matrix](experiment5/results/exp5_main_matrix.csv). Generating new candidate programs from scratch requires the model weights and a Linux GPU environment.

## What changed across the experiments?

| Study | What the AI could change | What happened |
| --- | --- | --- |
| 1. Pick the photos | Choose a rule for selecting two old photos. | Independent attempts averaged 61.3% on unseen rooms. Revising from feedback averaged 60.7%. [Scores](earlier-studies/photo-selection.csv) |
| 2. Pick the decision rule | Search 25 ways to use photos and movement history. | Increasing the budget from six to twelve attempts helped both groups. They ended at 69.67% and 69.50%. [Budget curve](earlier-studies/rule-search.csv) |
| 3. Write the program | Rewrite a Python controller or revise the best previous version. | All three groups improved on development routes. None beat the starting program on average in held-out rooms. |
| 4. Write a debugging guide | Carry a short learned instruction into a fresh program after taking away the old code. | One of three seeds produced a guide that helped one new starting program. The pilot stopped below its two-seed expansion threshold. |
| 5. Scale models, protocols & mentors | Scale `Qwen3` (`1.7B -> 4B -> 14B -> 30B-A3B-FP8`), add aggregate diagnostics (`C_agg`), room-stratified validation gating (`D`), geometric starter (`floor_geometry`), and 10-seed `30B -> 4B` guide transfer on 16 new AI2-THOR rooms. | **Phase transition at 30B**: iterative revision (`B`) significantly beats independent rewrites (`A`) by **+3.00 pp** (`[+1.48, +4.46]`, 4/5 seeds beat `v0`, same-seed `B47` solves 21/30 endpoint pairs). Room-gating (`D`) stabilizes `14B` (`+0.83 pp` over `A`). 10-seed `30B -> 4B` guide transfer yields 0/20 held-out wins despite 19/20 valid rules. |

The tasks and scoring rules changed between studies. Compare methods **within a study**.

## The main comparison

Each group used the same frozen coding model (`Qwen3-4B-Instruct-2507`), five paired seeds (`11, 29, 47, 71, 101`), and twelve proposals per seed (60 proposals and 7,200 dev evaluations per arm). Each candidate ran in a clean isolated Python `-I -S` worker (with Linux seccomp/chroot sealing in the formal run) and could consult the frozen visual tools at most twice per question. We selected programs on development data, locked the checkpoints, and scored each distinct frozen program once on the held-out set (14 unseen rooms, 120 questions).

| Condition | Dev correct / 120 (mean ± SD) | Held-out correct / 120 (mean ± SD) | Dev gain (pp) | Held-out gain (pp) | Overfitting gap (pp, mean ± SD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting program (`v0.py`) | 55.0 | 61.0 | 0.00 | 0.00 | 0.00 |
| A. Independent rewrites from `v0` | 61.4 ± 2.19 | 59.6 ± 0.55 | +5.33 | -1.17 | +6.50 ± 1.60 |
| B. Inherit best code + score history | 60.4 ± 2.88 | 59.4 ± 2.07 | +4.50 | -1.33 | +5.83 ± 0.83 |
| C. Inherit best + scores + error examples | 57.0 ± 1.41 | 58.8 ± 0.84 | +1.67 | -1.83 | +3.50 ± 1.49 |

Cross-seed variances (sample variance across 5 seeds) are 4.8 / 8.3 / 2.0 on dev and 0.3 / 4.3 / 0.7 on held-out for Arms A / B / C (see [main.csv](experiment3/results/main.csv) and [paired_seeds.csv](experiment3/results/paired_seeds.csv)). Room-cluster 95% bootstrap intervals across the 14 held-out rooms all span zero: `B - A = -0.17 pp` (`[-2.20, +1.72]`), `C - B = -0.50 pp` (`[-2.73, +1.73]`), and `C - A = -0.67 pp` (`[-3.17, +2.04]`) ([paired_room_intervals.csv](experiment3/results/paired_room_intervals.csv)).

### Budget, compute cost, and cost per success

All arms shared an identical proposal budget (60 coding-model calls and 7,200 dev evaluations across 5 seeds); wall-clock generation time is reported separately.

| Arm | Proposals | Total tokens (in + out) | Wall-clock (s) | Valid proposals | Accepted dev edits (tokens / edit) | Held-out wins > `v0` | Cost per held-out win |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 60 | 112,287 (84,420 + 27,867) | 535.3 | 35 / 60 (58.3%) | 11 (10,208 tok) | 0 / 5 | ∞ (no win) |
| B | 60 | 128,857 (102,005 + 26,852) | 519.2 | 44 / 60 (73.3%) | 6 (21,476 tok) | 1 / 5 (`B11`: 63) | 60 calls / 128,857 tok / 519.2 s |
| C | 60 | 142,871 (117,663 + 25,208) | 478.8 | 49 / 60 (81.7%) | 5 (28,574 tok) | 0 / 5 | ∞ (no win) |

Inheriting code and diagnostic examples raised proposal validity from 58.3% (A) to 73.3% (B) and 81.7% (C) and shrank the overfitting gap from +6.50 pp to +3.50 pp, but only 1 of 15 runs (`B11`, 63/120) beat `v0` on the sealed held-out set ([cost.csv](experiment3/results/cost.csv)).

### Concrete failure trace (`B47`: `r00 -> r03 -> r07`)

One edit (`B47` round 7) told the robot to trust the vision model’s `direct` turn logits when `tools.point()` returned `None` on both photos. On held-out room `FloorPlan22`, that rescued a **microwave** question (`368a21a5e9da04c409`, truth `left`) while simultaneously breaking a **stool** question (`0ae6c87fa46043d894`, truth `right`) that round 3 had previously fixed. Run `python3 experiment3/src/replay_trace.py` to replay the full `B47` chain live in isolated workers, or inspect [the recorded edit and its parent](experiment3/formal/runs/B47/r07.json), [the replay images for both cases](experiment3/results/B47_replay.jpg), and [the 2×2 factorial edit removal results](experiment3/results/factorial.csv). A limitation of this test was that both objects in each held-out target pair appeared in the same old photograph.

## What did the guide learn?

The follow-up introduced pairs where changing the target required changing the photo. Other pairs changed the endpoint or covered part of one old image. Eight pilot rooms were divided among learning, guide selection, adaptation and final evaluation. The last two rooms contained **six pairs**. One point required the correct photo and turn on both questions in a pair.

One [retained guide](experiment4/runs_v2/47/guide_lock.json) advised checking that a visual tool had returned a point before using its coordinates. With that sentence, one fresh program improved from **2/6 to 3/6** pairs. It now turned right for a laptop and left for a plant at the same endpoint. The other starting program stayed at 3/6, and the other two seeds kept the original guide. Neither group solved a complete endpoint-change pair. The small sample and single successful seed limit what we can claim about transfer.

![Guide transfer across four code revisions](experiment4/transfer_curve.png)

## Multi-scale scaling, protocol design & cross-scale transfer (Experiment 5)

To diagnose *why* Study 3 failed—model capacity, myopic single-example feedback, or paradigm-discovery barriers—we ran **145 additional sealed runs (1,740 proposals)** across four same-family `Qwen3` scales (`1.7B`, `4B`, `14B`, `30B-A3B-Instruct-2507-FP8`), five equal-budget arms (`A`, `B`, `C`, `C_agg`, and room-stratified validation gate `D`), two starting paradigms (`v0` vs. uncalibrated `floor_geometry`), and 10-seed cross-scale guide transfer (`4B -> 4B` vs. `30B -> 4B`) across both the original 8-room pilot and a newly collected 16-room AI2-THOR benchmark (`noshortcut_v2`, 96 questions / 48 pairs). All hidden scores were evaluated once inside the double-`chroot` + `libseccomp` + `uid 65534` verifier ([seal_exp5_container.py](experiment5/src/seal_exp5_container.py), [sealed_verifier.json](experiment5/sealed_verifier.json)).

### 1. Perceptual ceiling vs. code-search gap (Exp 5.0)

Fitting a single scale factor (`1.8x`) on `dev` only to correct `Qwen2.5-VL-7B`'s downward `point[1]` bias lifts `floor_geometry` from `68 -> 80/120` on `dev` and **`63 -> 67/120`** on `hidden` (19/30 endpoint pairs; oracle evidence frame reaches `69/120`, [exp5_0_ceiling_ruler.csv](experiment5/results/exp5_0_ceiling_ruler.csv)). In Study 3 (`4B`), **47/52 invalid proposals (90.4%)** died from `visual budget exceeded`, and only **1/128 valid proposals** actually used `right_of_end_m` in computation ([exp5_0_exp3_failure_audit.csv](experiment5/results/exp5_0_exp3_failure_audit.csv)).

### 2. Model-scale phase transition on `v0` (`B` vs. `A`, Exp 5.1)

| Qwen3 Scale (identical `RULES`, 5 seeds × 12 rounds) | Arm A Hidden / 120 | Arm B Hidden / 120 | `B - A` (room-cluster 95% CI) | Arm B wins > `v0` | Cost / hidden win (Arm B) | Arm B endpoint pairs / 30 | Arm B offset usage / 60 |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `Qwen3-1.7B` | 61.4 ± 3.13 | 59.8 ± 0.45 | **-1.33 pp** `[-2.22, -0.61]` | 0 / 5 | ∞ | 0.0 | 24 |
| `Qwen3-4B-Instruct-2507` *(Exp 3)* | 59.6 ± 0.55 | 59.4 ± 2.07 | **-0.17 pp** `[-2.20, +1.72]` | 1 / 5 | 60 calls / 128.9k tok | 0.0 | 0 |
| `Qwen3-14B` | 59.6 ± 1.67 | 58.8 ± 1.30 | **-0.67 pp** `[-2.59, +1.21]` | 0 / 5 | ∞ | 0.2 | 6 |
| **`Qwen3-30B-A3B-FP8`** | 57.8 ± 1.30 | **61.4 ± 2.61** | **+3.00 pp `[+1.48, +4.46]`** | **4 / 5** | **15 calls / 32.9k tok** | **5.4** | **28** |

- **Same-seed mechanistic contrast (`B47`: `4B` vs. `30B`)**: On seed `47`, `4B B47` ignored `right_of_end_m` and regressed to `59/120` (`0/30` endpoint pairs). On the exact same seed, `30B B47` (`0bc21e13e727`) synthesized `lateral = right_offset ± d * (1 - h)` combining `locate()`, `point()`, and `right_of_end_m`, reaching **`64/120` hidden** (`dev 63`, negative overfit gap) and solving **`21/30` endpoint-change pairs**. On seed `11`, `30B C11` (`c8da90c44563`) reached **`67/120` hidden** (`dev 69`).

### 3. Protocol trade-offs, starting-paradigm sensitivity & 10-seed guide transfer (Exp 5.2–5.4)

- **Validation gating vs. single-case diagnostics** ([exp5_main_matrix.csv](experiment5/results/exp5_main_matrix.csv), [exp5_paired_room_intervals.csv](experiment5/results/exp5_paired_room_intervals.csv)): At `14B`, splitting `dev` into 8 search + 4 stratified gate rooms (`Arm D`) was the best arm (`60.6 ± 0.55`, significantly beating `A` by `+0.83 pp [+0.16, +1.72]`, cutting overfitting gap in half). At `30B`, strict non-degradation gating (`D: 59.4`) became overly conservative compared to full-dev inheritance (`B: 61.4`, `D - B = -1.67 pp [-3.00, -0.47]`), while error examples (`C`) maximized dev (`62.0`) but amplified overfitting (`+7.00 pp`) and variance (`SD = 4.34`).
- **In-paradigm refinement (`floor_geometry` starter)**: Starting from uncalibrated `floor_geometry` (`dev 68`, `hidden 63`), `14B` achieved **5/10 held-out wins** across Arms A/B (`A: 63.8 ± 0.84`, peak `65/120` with `11/30` endpoint pairs, `overfit_gap = -0.17 pp`), whereas from `v0` it had `0/25` wins.
- **10-seed cross-scale mentor-student transfer** ([exp5_mentor_transfer.csv](experiment5/results/exp5_mentor_transfer.csv)): Across 80 paired trials (`4B -> 4B` and `30B -> 4B` on 8-room `pilot` and new 16-room `noshortcut_v2`), the `30B` mentor produced **19/20 valid physics-grounded debugging rules**, yet the frozen `4B` student retained `0/20` on single-step calibration (`0/40` held-out pair wins across all four 10-seed groups), exposing a sharp mentor-student execution bottleneck.

## Where to look

- [All 180 Study 3 attempts](experiment3/formal/runs), [frozen checkpoints](experiment3/formal/candidate_lock.json), and [per-program held-out decisions](experiment3/formal/hidden_results).
- [Study 5 pre-registration](experiment5/prerun_lock.json), [all 1,740 Study 5 attempts](experiment5/runs), [Study 5 locked checkpoints](experiment5/candidate_lock.json), [double-chroot verifier receipt](experiment5/sealed_verifier.json), [sealed hidden decisions](experiment5/hidden_results), [16-room AI2-THOR `noshortcut_v2` features & splits](experiment5/dataset/noshortcut_v2), and [10-seed cross-scale mentor runs](experiment5/mentor_runs).
- [Evaluation inputs and frozen splits](experiment3/dataset), including cached public visual readings for decision replay. The published splits were held out during the original search and are now available for inspection.
- [Follow-up split](experiment4/dataset/pilot/split.json), [revised pilot runs](experiment4/runs_v2), [sealed pilot scores](experiment4/pilot_results_v2), and [both pilot versions’ costs](experiment4/budget.csv).
- The original setup used AI2-THOR, `Qwen3-4B-Instruct-2507` for coding, `Qwen2.5-VL-7B-Instruct` and `CLIP` for visual readings, and two RTX 5090 cards. See the [inference environment](pilot/policyenv.freeze), [simulator environment](pilot/simenv.freeze), [frozen dataset hashes](experiment3/formal/dataset_lock.json), [visual model hashes](protocol/model.sha256), and [original run manifest with all model hashes](experiment3/formal/prerun_lock.json). Machine-specific model paths have been replaced by portable names in this release.
- **Track A5 checklist summary**: sealed single-shot held-out evaluation ([score_sealed.py](experiment3/src/score_sealed.py), [isolation.py](experiment3/src/isolation.py), [execute.py](experiment3/src/execute.py)); equal-budget A/B/C comparison with separate wall-clock reporting ([cost.csv](experiment3/results/cost.csv)); dev-vs-held-out overfitting gap and 5-seed variance ([main.csv](experiment3/results/main.csv), [paired_seeds.csv](experiment3/results/paired_seeds.csv)); one-command table reproduction ([analyze_results.py](experiment3/src/analyze_results.py)) and live isolated trace replay ([replay_trace.py](experiment3/src/replay_trace.py)).
