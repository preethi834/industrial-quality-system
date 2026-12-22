# Implementation plan

Persistent checklist and session hand-off (blueprint §7.6). A new session starts here, then runs
`make setup && make check`.

Status labels (blueprint §7.1): **planned** · **in progress** · **working (tested)** · **known issue**.

## Roadmap

| Step | Scope (blueprint §5) | Status |
| --- | --- | --- |
| 0 | Foundation: repo, settings, logging, databases, service skeletons, CI, docs | **done** (`v0.1-step0`); CI green on `main` |
| 1 | P2 L1: defect detector (PatchCore / EfficientAD + supervised baseline) + demo | **done** (`v0.1-step1`, merged in PR #2): 15/15 categories, both protocols; EfficientAD deferred (KNOWN_ISSUES #15) |
| 2 | P2 L2–3: MVTec AD 2 / VisA + conformal threshold | **done** (`v0.1-step2`, merged in PR #4): gates 1–4 met; CI green on `main` (`707b866`) |
| 3 | P1 L1–2: diagnosis agent (hybrid RAG + KG, MCP, 8D) + evaluation | **merged** (`v0.2-steps3-5`, PR #3; CI green on `main`, `c89c9af`): minimum version 3a–3d working (tested) on simulator cases; 3f NHTSA pilot labelled; 3e LLM gateway, dense retrieval, Neo4j graph (3g) planned (`docs/notes/step-3.md`, `step-3f.md`) |
| 4 | P1 L3: conformal cause sets | **merged** (`v0.2-steps3-5`, PR #3): working (tested) on simulator cases; gate 1 (real test split) open, KNOWN_ISSUES #19 (`docs/notes/step-4.md`) |
| 5 | Factory simulator + scientist agent | **done** (`v0.2-steps3-5`, merged in PR #3): gates 1–3 and universal gate passed; CI green on `main` (`c89c9af`) (`docs/notes/step-5a.md`, `step-5b.md`) |
| 6 | Cost-aware accept / reject / review | **done** (`v0.1-step6`, merged in PR #6): gates 1–3 met (ADR-011, EXP-6-01) |
| 7 | Integrated quality loop (vision event → diagnosis case) | **done** (`v0.1-step7`, merged in PR #8): gates 1, 2, 4–7 met; gate 3 met for the plumbing only, KNOWN_ISSUES #46 (`docs/notes/step-7.md`, ADR-015, ADR-016) |
| 8 | Advanced features (8a–8g), one at a time | **in progress**: 8a smart questions on branch `feat/8a-smart-questions` (EXP-8-01, ADR-017); order 8a → 8b → 8c → 8d → 8e → 8g → 8f |
| 9 | Public proof of work (benchmark release, report, video) | planned |

## Step 0 — Foundation

| Sub-step | Content | Commit | Status |
| --- | --- | --- | --- |
| 0a | uv workspace (six packages), CPU-only torch index, Linux x86_64 lock, repo skeleton | `b6c666f` | working (tested) |
| 0b | `iqs_common`: settings, logging, db, ids, taxonomy model, events | `51c0ea0` | working (tested) |
| 0c | Cause taxonomy v0.1.0 (10 causes), config test, AI4I labelling guide | `516a244` | working (tested) |
| 0d | Compose (Postgres 16 + pgvector, Neo4j 5.26), Alembic baseline, outbox model | `98baecc` | working (tested) |
| 0e | Vision + diagnosis skeletons: `/health`, `/ready`, `/v1/capabilities`, API key, Docker images | `18c3700` | working (tested) |
| 0f | CI workflows, local pre-commit hooks, single mypy command | `3583846` | working locally; known issue: not run on GitHub |
| 0g | Docs: architecture, plan, decisions, experiments, testing, known issues, changelog | this commit | working |

Blueprint "done when" for step 0:

- [x] `make setup && make test` works; `make up` starts the stack on a clean checkout (+ `.env`)
- [x] both services answer `/health` (and `/ready`) in Docker — verified 2026-11-17
- [x] docs exist with real content
- [x] green CI on `main` — confirmed 2026-11-21 (`ci` #9, `docker` #5 on `f459752`; KNOWN_ISSUES #1 closed)

## Step 1 — Project 2 Layer 1

| Sub-step | Content | Commit | Status |
| --- | --- | --- | --- |
| 1a | Blueprint Rev 2, actions on Node 24 (SHA-pinned), asset allowlist + approval scripts, vision profile, KNOWN_ISSUES renumbered | `76debd5`, `a6d3876` | working (tested) |
| 1b | MVTec adapter, manifests (15 categories), preprocessing, synthetic fixtures | `ad7bb04` | working (tested) |
| 1c | CPU PatchCore, metrics, MLflow, train/evaluate/report scripts, queue | `903d949` | working (tested): 30 models trained, reload check exact |
| 1d | Inspection API, heatmaps, registry, VLM interface, latency benchmark | `3ed8bfe`, `2ddd22e` | working (tested); latency p50 529 ms / p95 560 ms (EXP-1-03) |
| 1e | Supervised ResNet-18 baseline | `32452e3` | working (tested): run on all 15 (EXP-1-02) |
| 1f | Dashboard + image + smoke test | `b5244dc`, `a5aca26` | working: Docker smoke + dashboard client with the 15 deploy models (images rebuilt 2026-11-21, smoke passed again) |
| 1g | EfficientAD notebook, run bundles, import | `34b7d3e` | code working (tested); not run, deferred (KNOWN_ISSUES #15) |
| 1h | Docs, results, tag `v0.1-step1` | `e2a181f`, `a8f743a`, `cdab144`, `5e644ad` | done; tag on `f459752` |

Step 1 gates (blueprint Rev 2 §5):

- [x] (1) AUROC for all 15 categories, official and deploy (EXP-1-01)
- [x] (2) same-seed rerun within ±0.005 — toothbrush Δ = 0.0000
- [x] (3) deviations vs anomalib — 14/15 within ±0.02; grid +0.028 investigated (#11), pill +0.020 noted (#14)
- [x] (4) API 200 / 415 / 401 — tests + Docker smoke
- [x] (5) dashboard against Docker with the **deploy** models — smoke test + dashboard client in the container (screw defect → anomalous); images rebuilt 2026-11-21 and re-checked (#16 resolved)
- [x] (6) EfficientAD deferred in KNOWN_ISSUES #15 (confirmed by the owner 2026-11-21)
- [x] universal gate: CI green on `main` (`ci` #9, `docker` #5 on `f459752`), tag `v0.1-step1` pushed

## Step 2 — Project 2 Layers 2–3

| Sub-step | Content | Commit | Status |
| --- | --- | --- | --- |
| 2f | VisA + MVTec AD 2 adapters, manifests, verified imports; 4 deploy models | `27227f0` | working (tested); models trained 2026-11-21 (EXP-2-01) |
| 2a | Split-conformal + (α, δ) thresholds, Clopper–Pearson, Beta-binomial prediction | `368c05c` | working (tested) |
| 2b | `scripts/calibrate.py`, scores.json / calibration.json, D1 policy, leakage refusal | `238bc31` | working (tested): 19 categories calibrated |
| 2c | Repeated-split validity check, conformal reports, guarantee plot | `263c248` | working (tested): gate passes 19/19 (EXP-2-02) |
| 2d | Shift experiment (real AD 2 conditions + synthetic) | `8c5c74e` | working (tested): run 2026-11-21 (EXP-2-03) |
| 2e | `/v1/calibrations`, conformal threshold in inspections, model-evaluation page | `a9efe42` | working (tested); not yet checked in Docker |
| 2g | Results + docs (ADR-010, KNOWN_ISSUES #17 update, #28–#32) | this commit | done |

Step 2 gates (blueprint Rev 2 §5):

- [x] (1) AUROC for ≥ 2 MVTec AD 2 (vial, fruit_jelly) and ≥ 2 VisA (cashew, pipe_fryum) categories logged (EXP-2-01)
- [x] (2) calibration set smaller than ⌈1/α⌉ − 1 refused — unit tests + API 422
- [x] (3) R = 100 resplits, mean FA ≤ α + 3 SE: pass for all 11 α = 0.02 categories and the 8 at α = 0.05 / 0.10 (#31); fixed split fails for leather / carpet (#17, investigated as non-exchangeability)
- [x] (4) shift experiment executed and reported (`reports/shift_experiment.md`)
- [x] universal gate: CI green on `main` (`707b866`, PR #4), tag `v0.1-step2` pushed

## Steps 3–5 — diagnosis agent, conformal cause sets, simulator + scientist

Built on branches `step-5` → `step-3` → `step-4` → `step-5b` while step 1 was in progress;
merged with `main` (after `v0.1-step1`) on 2026-11-21. Details, gate tables and results are in
`docs/notes/step-{3,3f,4,5a,5b}.md`; decisions in ADR-006 to ADR-009.

| Sub-step | Content | Commit | Status |
| --- | --- | --- | --- |
| 5a | Simulator, faults, export with separate ground truth, case generator, CLI | `ebe1d9b`…`af222ab` | working (tested) |
| 3a–3d | Case corpus, hybrid retrieval, novelty, agent + 8D + MCP tickets, evaluation | `1523106`…`1946b38` | working (tested), simulator only |
| 3e* | `dx_corpus_v2` (harder corpus for step 4; committed as "3e", see step-3 notes) | `a55bb36` | done |
| 4a–4d | Conformal thresholds, calibration run, agent/API sets, evaluation, APS default | `18a72aa`…`8925dc5` | working (tested), simulator only |
| 5b | Scientist templates, runner + BH, null check, `sci_eval_v1`, all-causes for novel cases, migration 0004 | `9490ece`…`393a091` | working (tested) |
| 3f | NHTSA reader, labelling sheet, downloads, 50-row pilot labelled | `5ec161f`…`0696546` | in progress (full sheet planned) |
| 3e / 3g | LLM gateway (Ollama only), dense retrieval + reranker, Neo4j graph | — | planned |

- [x] Step 5 gates 1–3 (determinism and access, 1,000-run null check, evaluation family committed first)
- [x] Step 4 gates 2 and 3 (resplit validity, new-problem stress test)
- [ ] Step 4 gate 1: coverage on the real (NHTSA) test split — KNOWN_ISSUES #19
- [x] universal gate for steps 3–5: CI green on `main` (`c89c9af`, PR #3), tag `v0.2-steps3-5` pushed

## Step 6 — cost-aware decisions (P2 signature move B)

Decisions 1–14 approved by the owner on 2026-11-22 (ADR-011). Euro values are assumptions.

| Sub-step | Content | Commit | Status |
| --- | --- | --- | --- |
| 6a | Cost config, closed-form cut-offs, guaranteed + unconstrained policies, Platt / isotonic, prior shift | `7868db7` | working (tested) |
| 6b | `scripts/evaluate_costs.py`, leak test, bootstrap, sensitivity, report + SVG | `7f526a0` | working (tested): 17 categories (EXP-6-01) |
| 6c | `decision.json`, `cost_decision` in inspections, capability, dashboard view | `e4f14cc` | working (tested); not yet checked in Docker |
| 6d | Docs: EXP-6-01, ADR-011, KNOWN_ISSUES #33–#36, guarantee-claimed pooled block | this commit | done |

Step 6 gates (blueprint Rev 2 §5):

- [x] (1) tests pass — 58 new tests + the touched API / dashboard tests ; full `make check` 2026-11-22: pre-commit clean, 574 passed, 20 deselected
- [x] (2) probability-fit split disjoint from calib and sup_test — manifest test on all 19 committed manifests
- [x] (3) every cost number in EXPERIMENTS.md followed by the cost-file hash (`e860bf58b48c`)
- [x] recorded: cost per 10,000 for guaranteed / unconstrained / fixed threshold, review share, realised FA of the guaranteed policy (14/495 = 0.028), sensitivity over 45 cost ratios + defect rate + α
- [x] universal gate: merged in PR #6, tag `v0.1-step6`
- [x] owner: `reports/costs_vision.json` committed, secret-scan exclude added (KNOWN_ISSUES #36); #33 kept as is (no per-category choice on the test set)

## Step 8 — advanced features, one sub-step per branch and PR

Order approved by the owner on 2026-12-10: 8a → 8b → 8c → 8d → 8e → 8g → 8f. GPU work only on
free Kaggle notebooks; no paid services.

### 8a — smart questions (P1 L4)

Decisions approved 2026-12-10 (ADR-017): free evidence = alarm + reject reason (one
sensitivity run with the concentration codes free); τ by a fixed dev rule (smallest τ with
wrong-stop ≤ 5 %, giving 0.95); conformal set untouched, the network is a separate ranking; new
frozen family `qa_eval_v1`; wrong stops censored at Q_max + 1 and reported separately;
misspecification check with perturbed symptom rules.

| Sub-step | Content | Commit | Status |
| --- | --- | --- | --- |
| 8a-1 | Cause-symptom Bayesian network (NumPy, pgmpy cross-check), EIG | `d1c041d` | working (tested) |
| 8a-2 | `configs/diagnosis/questions.yaml`, simulated answerer (noise, perturbed rules) | `87aedf6` | working (tested) |
| 8a-3 | `qa_eval_v1` family manifest, committed before its first evaluation | `1406dfd` | done |
| 8a-4 | Ask-until-confident loop, fit + dev selection, evaluation, report | `7e90907` | done (EXP-8-01, simulator only) |
| 8a-5 | Agent node `select_question`, `GET /next-question`, `POST /answers`, dashboard page, capability `smart_questions`, prior from confirmed counts | `9d23738` | working (tested), e2e on the compose stack |
| 8a-6 | Docs: ADR-017, EXP-8-01, KNOWN_ISSUES #44 resolved and #48–#52, roadmap | this commit | done |

Step 8a gate (blueprint §5): on ≥ 200 simulator cases, mean questions until the true cause is
top-1 with posterior ≥ τ, EIG vs random vs fixed order, paired bootstrap 95 % CI.

- [x] 284 known-cause cases; EIG 7.00 vs fixed 10.55 vs random 12.56; EIG − random −5.55
  [−5.86, −5.23], EIG − fixed −3.55 [−3.93, −3.17] (EXP-8-01)
- [x] `make check`, `make test-e2e` (answers through the API on the Postgres checkpoint)
- [ ] universal gate: PR + CI on `main` (owner)

## Hand-off notes

### 2026-11-22 — step 6 done locally (6a–6d), branch `step-6`, not pushed

- **Done:** 6a–6d committed on `step-6` (from `origin/main` `2aa025d`). No training, no Docker,
  no new dependencies, `uv.lock` unchanged. `decision.json` written for 17 categories under the
  git-ignored `models/patchcore/*/deploy/`.
- **Results (assumed costs):** pooled guaranteed €3,405 vs fixed q̂ €7,547 per 10,000 parts over
  17 categories; €3,395 vs €4,338 over the 14 with the guarantee claimed (saving CI includes 0,
  #33). Realised FA of the guaranteed policy 0.028 (mean α 0.035).
- **Owner decisions:** #36 JSON committed with a secret-scan exclude; #33 guaranteed policy kept
  in every category. Full `make check` run before the push; branch pushed for the PR.
- **Open:** Docker check of the inspection route with `cost_decision`; PR merge + tag (owner).
- **Next:** step 7.


### 2026-11-21 — step 2 done locally (2a–2f), branch `step-2`, not pushed

- **Done:** VisA cashew / pipe_fryum and MVTec AD 2 vial / fruit_jelly imported (SHA-256 verified)
  and trained (deploy); 19 categories calibrated; gate 3 passes 19/19; shift experiment run.
  Results: EXPERIMENTS EXP-2-01…03; reports `reports/conformal_*.md`, `reports/shift_experiment.md`.
- **Read first:** KNOWN_ISSUES #17 (leather / carpet fixed split fails: non-exchangeable), #28–#32.
- **Merged `origin/main` (`c89c9af`, steps 3–5) into `step-2`** on 2026-11-21; the vision
  validity script is now `scripts/evaluate_vision_conformal.py` (name clash with step 4).
- **Numbering:** new known issues from #28, ADRs from ADR-010 (step-5b, PR #3, adds #18–#27 and
  ADR-006…009). **Next:** Docker
  check of `/v1/calibrations` and the model-evaluation page; push / PR only with permission.

### 2026-11-21 — steps 3–5 merged with main (branch `step-5b`)

- `origin/main` (step 1, `v0.1-step1`) merged into `step-5b`; conflicts in
  `.pre-commit-config.yaml` (both detect-secrets excludes kept), `configs/assets.yaml` and
  `docs/APPROVALS.md` (all entries kept). The proposed ADRs from the step notes are now
  ADR-006 (step 3), ADR-007 (step 4), ADR-008 (step 5a) and ADR-009 (step 5b).
- `make check`: 421 passed, 2 skipped; `make test-integration`: 20 passed (Docker, `nice -n 19`).
- **Next:** PR `step-5b` → `main`; then the NHTSA full sheet (~190 rows), the step 3e LLM
  gateway (needs approval) and step 6 decisions (`docs/notes/step-6.md`).

### 2026-11-21 — step 1 done locally (1h)

- **Done:** queue 28/28 rc = 0 (2026-11-20 18:38 → 2026-11-21 01:05). Supervised baseline (15
  categories, 22 min), same-seed rerun (toothbrush, Δ = 0), reload check (30 models, exact),
  reports for both protocols, Docker demo with the deploy models, latency benchmark. `make check`:
  199 tests, ruff, mypy, hooks pass. Results: EXPERIMENTS EXP-1-01…03.
- **Owner decisions 2026-11-21:** EfficientAD deferral confirmed (#15); images rebuilt with network
  access and smoke-tested (#16); branch `step-1` pushed for a PR; tag `v0.1-step1` only after CI is
  green on `main`.
- **Next:** step 2 with the decisions of 2026-11-20 (A1 VisA cashew + pipe_fryum, archive
  1,929,840,640 bytes; A2 MVTec AD 2 vial + fruit_jelly, archives in Windows Downloads, not yet
  imported; A3 `scipy` direct dependency; A4 skipped; D1 α = 0.02 only where n ≥ 49, else 0.05,
  toothbrush 0.10; D2 δ = 0.1; D3 deploy-only for new datasets; D4 cap fit at 400). Read #17
  (non-exchangeable train/test goods) before the conformal work.

### 2026-11-19 — step 1 stopped for the day (13:31)

- **Done:** 1a–1g code committed locally (not pushed), 199 unit/API tests pass, hooks + mypy
  clean. MVTec AD imported (SHA-256 verified) into `data/raw/mvtec_ad`; archive copy kept in
  `data/raw/archives/` (5.3 GB, can be deleted). Weights fetched and verified. Official PatchCore
  models: **bottle, grid** (`models/patchcore/<cat>/official/`, MLflow `mlruns/mlflow.db`).
- **Stopped:** screw official was 7 of ~38 min in; no files written; MLflow run marked KILLED.
- **Restart the queue** (compose stack stopped first; completed jobs are skipped):

  ```bash
  make down
  Q="official:screw deploy:bottle deploy:grid deploy:screw"
  for c in toothbrush metal_nut transistor zipper capsule cable tile wood leather pill carpet hazelnut; do Q="$Q official:$c"; done
  for c in toothbrush metal_nut transistor zipper capsule cable tile wood leather pill carpet hazelnut; do Q="$Q deploy:$c"; done
  nohup scripts/run_patchcore_queue.sh "$Q" > reports/logs/queue.log 2>&1 &
  tail -f reports/logs/queue.log
  ```

  Then (after the queue): `uv run python scripts/train_supervised.py --categories <all 15>`;
  same-seed rerun `uv run python scripts/train_detector.py --categories toothbrush --protocol official --models-dir models/patchcore_repro`;
  reload check `uv run python scripts/evaluate_detector.py --protocol official --categories <done>`;
  `uv run python scripts/report_patchcore.py --protocol official` (and `--protocol deploy`);
  Docker demo `make up PROFILES=vision && SMOKE_PORTS=8001 make smoke`;
  latency `uv run python scripts/benchmark_inspections.py --category bottle --requests 100`.
- **Estimate:** ~8–10 h for the remaining 28 queue jobs with nothing else on the CPU.



### 2026-11-17 — end of step 0 (0d–0g)

- **Done:** 0d–0g committed locally on branch `step-0` (not pushed). 121 unit/API tests and 15
  integration tests pass; one `mypy` run over 38 files is clean; all 13 pre-commit hooks pass;
  compose `apps` profile passes `scripts/smoke_test.sh`.
- **Broken / open:** CI never ran on GitHub; actions not SHA-pinned; one unexplained integration
  failure (1 of 6 runs). See `KNOWN_ISSUES.md`.
- **Local state:** `.env` exists (git-ignored, random passwords and API key); Docker volumes
  `iqs_pg_data`, `iqs_neo4j_data`, `iqs_neo4j_logs` hold migration `0001`; images
  `iqs-vision:dev`, `iqs-diagnosis:dev` are built; stack is stopped.
- **Next:** push `step-0`, get CI green, merge to `main`, tag `v0.1-step0`; then step 1.
