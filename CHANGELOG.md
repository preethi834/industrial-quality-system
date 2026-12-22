# Changelog

All notable changes to this project. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow the roadmap tags (`v0.1-step0`, `v0.1-step1`, ...).

## [Unreleased] — cloud GPU work on Kaggle

### Added
- `scripts/kaggle_session.py`: finds the private MVTec AD input (archive or unpacked), fetches the
  four approved downloads on Kaggle only (size + checksum verified) and checks that a notebook's
  output holds nothing but run bundles.
- `cloud` section in `configs/assets.yaml`; approvals recorded in `docs/APPROVALS.md`.
- Run bundles, format 2 (`iqs_common.run_bundle`): kinds `inpaint` and `lora` with an allowlist of
  members and checks of the commit and the committed input files. EfficientAD bundles (format 1)
  import as before.
- `finetune/README.md`: rules and one-time setup for the Kaggle notebooks.
- EfficientAD on Kaggle (#15): notebook for GPU T4 x2, `scripts/run_efficientad_queue.py` (one
  category per GPU, time budget, finished / failed / not-run summary), the category order fixed
  in `configs/vision/efficientad_queue.yaml`, and a step-by-step README. Not run yet.
- Counterfactual images (step 8g): `iqs_vision.explain.counterfactual` (repair masks, OpenCV
  baseline, compositing, SSIM outside the mask), 60 frozen defects and settings, a Kaggle notebook
  for diffusion inpainting whose bundle holds only generated pixels inside the mask, and
  `scripts/evaluate_counterfactual.py` for the local PatchCore comparison. Not run yet; the API
  capability stays off.
- Own small model (step 8f): prompt and answer schema (`iqs_diagnosis.llm`), examples from
  simulator ground truth and the 8D template, a Kaggle CPU notebook that builds them, a GPU
  notebook for LoRA on Qwen2.5-1.5B-Instruct, and `scripts/evaluate_lora.py`, which recomputes the
  metrics locally from the predictions. Not run yet; not connected to the agent.

### Changed
- `*.zip` and `release/bundles/` are git-ignored, so a run bundle cannot be committed.
- `scripts/import_run_bundle.py` rejects detector bundles trained with other settings than the
  committed config; `--smoke` installs a smoke run apart from real results.

### Fixed
- EfficientAD training normalised its maps with the good test images (anomalib's default). It now
  holds out a seeded 10 % of the train images, and always computes the normalisation after the
  last step instead of at the last epoch end. No model had been trained with the old code.

## [Unreleased] — fresh-clone setup, part C

### Added
- `make demo-model CATEGORY=<mvtec category> ARCHIVE=<hand-downloaded archive> APPROVE=yes`
  (`scripts/demo_model.py`): shows the dataset and backbone licences and refuses without
  approval; uses images already present when they match the split manifest, otherwise checks
  the archive's SHA-256 in place and extracts only that category (never into a linked folder);
  verifies or downloads the allowlisted backbone weights; trains PatchCore on CPU (deploy
  protocol) and sets the conformal threshold; never replaces a model without `FORCE=yes`;
  writes `demo_model_timing.json`. `bottle`: 576 s on the dev laptop (AMD Ryzen 7 5700U),
  image AUROC 1.00, threshold 1.467.
- README: "A real model" section with the measured time; Troubleshooting and the quality-loop
  section point to `make demo-model`.

## [Unreleased] — fresh-clone setup, part B

### Added
- `make demo` (`scripts/synthetic_demo.py`): zero-download SYNTHETIC demo on its own compose
  project `iqs-synth` (own volumes; `models/`, `data/` and the dev databases untouched). Builds
  synthetic stripe images, a tiny random-init PatchCore, the case library and a simulated
  tool-wear run in `.synthetic-demo/` (git-ignored), applies the migrations and streams until a
  case awaits confirmation (never confirms). 78 s on the dev laptop after `make build` with
  the world already built (about 20 s more on the first run).
  `make demo-down` removes the demo stack and its volumes.
- `.github/workflows/fresh-clone.yml`: `make setup` → `make env` → `make build` → `make demo` →
  smoke → one case awaits confirmation → clean `git status`; on pull requests and on demand.
- `scripts/prepare_loop.build_synthetic_world`; `scripts/stream_loop_demo.stream_until_case`
  shared by `make loop-demo` and `make demo`; the e2e fixture uses the shared case-library
  builder.
- `scripts/smoke_test.sh` inspects a `make demo` sample image when no MVTec image is present.
- Worker healthchecks (`docker-compose.loop.yml`): `run_worker` touches a heartbeat file
  (`IQS_WORKER_HEARTBEAT_FILE`, at most every 5 s); vision-worker and diagnosis-worker are
  unhealthy when it is missing or older than 120 s. Fixes `up --wait` (`make up-loop`,
  `make demo`) on Compose versions that refuse to wait on a container with a disabled
  healthcheck ("has no healthcheck configured", GitHub runner; v5.7.0 locally accepted it).
- README: fresh-clone Quickstart (`make env` → `make build` → `make demo`); Troubleshooting for
  the demo/dev port clash and for "No detector models installed".

## [Unreleased] — fresh-clone setup, part A

### Added
- `make env` (`scripts/make_env.py`): creates `.env` from `.env.example` with random hex
  passwords and API key (mode 600); never overwrites an existing `.env`; secrets never printed.
- `IQS_DASHBOARD_HOST_PORT` (default 8501) for the dashboard's host port, like the other
  `IQS_*_HOST_PORT` variables; `scripts/smoke_test.sh` reads the port variables too.
- README: Requirements and Troubleshooting (missing `.env`, ports in use, missing loop data,
  Quality Loop page not reachable); Quickstart uses `make env`.

### Fixed
- `tests/e2e/test_quality_loop.py`: SQLAlchemy 2.1 `SADeprecationWarning` for `Result.tuples()`.

## [Unreleased] — dev loop stack setup (after `v0.1-step7`)

### Added
- `make loop-data` (`scripts/prepare_loop.py`): prepares `IQS_LOOP_DIR` for `make up-loop`
  (case library + simulated `tool_wear_m1` run, synthetic linkage to `data/raw/mvtec_ad`);
  ground truth stays in a sibling `<loop>_world/` that is never mounted. `scripts/demo_loop.py`
  builds its world with the same code.
- `make loop-demo` (`scripts/stream_loop_demo.py`): streams the prepared run into the dev stack
  until a new-defect case awaits confirmation; it does not confirm (the engineer does, on the
  dashboard's Quality Loop page).

### Fixed
- Fresh clone: `make up-loop` crashed the diagnosis container with
  `FileNotFoundError: '/app/library/library.jsonl'`. It now stops first with
  "run `make loop-data` first"; diagnosis itself also names `make loop-data` if the library is missing.
- Quality Loop page on the compose stack showed "API not reachable": the dashboard had no
  `IQS_DASHBOARD__DIAGNOSIS_URL` and called `localhost` inside its own container. The loop
  compose file now sets `http://diagnosis:8002`.
- Default `IQS_LOOP_DIR` moved from `./data/quality_loop` (not git-ignored; Docker created it
  as root when the folder was missing) to `./data/interim/quality_loop` (git-ignored).

## [Unreleased] — step 6 (cost-aware accept / reject / review)

All euro values are **assumptions** (`configs/costs/example_costs.yaml`, sha256 `e860bf58b48c…`).

### Added
- **6a** `iqs_vision.decision`: frozen `CostConfig` (values must be labelled assumptions),
  closed-form cut-offs, guaranteed policy (accept iff score ≤ q̂) and unconstrained policy,
  Platt calibration with prior shift, isotonic comparison, Brier / ECE / reliability.
- **6b** `scripts/evaluate_costs.py`: cost per 10,000 parts per category and pooled, bootstrap
  intervals, sensitivity over cost ratios / defect rate / α, `reports/costs_vision.md` and
  SVG figures (EXP-6-01); gate-2 leak test on all committed manifests.
- **6c** `cost_decision` in `POST /v1/inspections` and capability `cost_decisions` (only when
  cost config, matching `decision.json` and conformal threshold exist); setting
  `IQS_VISION__COST_CONFIG`; dashboard inspection page shows the decision and expected costs.

## [Unreleased] — step 2 (P2 Layers 2–3: hard benchmark + guarantee)

### Added
- **2f** VisA (cashew, pipe_fryum) and MVTec AD 2 (vial, fruit_jelly) adapters and manifests;
  split `shift` for MVTec AD 2 lighting conditions; archive SHA-256 recorded in
  `configs/assets.yaml` and `docs/APPROVALS.md`; `--dataset` for make_splits / train / evaluate;
  4 deploy models trained (EXP-2-01).
- **2a** `iqs_vision.calibration`: split-conformal threshold with the n ≥ ⌈1/α⌉ − 1 refusal,
  (α, δ) threshold from the Beta coverage law, Clopper–Pearson intervals, Beta-binomial
  prediction of the realised false-alarm rate; `scipy` as a direct dependency.
- **2b** `scripts/calibrate.py`: per-image `scores.json` + `calibration.json` per model, α by
  policy D1, leakage refusal, validation-only check for MVTec AD 2.
- **2c** Repeated-split validity check, `scripts/evaluate_vision_conformal.py`, reports
  `reports/conformal_<dataset>.{md,json}` and guarantee plots (EXP-2-02).
- **2d** `scripts/shift_experiment.py`: real MVTec AD 2 lighting conditions + six synthetic
  photometric shifts (EXP-2-03).
- **2e** `GET/POST /v1/calibrations`, conformal threshold and `threshold_note` in inspections,
  `conformal_threshold` capability, dashboard model-evaluation page.

### Changed
- Masks: any nonzero pixel is a defect (VisA region-id masks); MVTec AD results unchanged.

## [Unreleased] — steps 3–5 (diagnosis agent, conformal cause sets, simulator + scientist)

All diagnosis numbers are **simulator results, not real-world results** (KNOWN_ISSUES #18).

### Added
- **5a** Factory simulator `iqs_sim`: SimPy line L1 (4 stations, 5 machines), batches,
  shifts, sensors (temperature, ambient, spindle load, vibration, tool wear, commanded vs
  actual power); 10 injectable faults named as the taxonomy `simulator_fault`s; scenario
  YAMLs in `configs/simulator/scenarios/`; Parquet export with a separate `ground_truth/`;
  case generator; `scripts/simulate.py` (run / validate / family). ADR-008.
- **3a–3d** Diagnosis agent, minimum version (no LLM): simulator case corpus `dx_corpus_v1`
  and symptom vocabulary; hybrid retrieval (BM25 + feature vector), vote scoring and a
  novelty threshold; LangGraph agent with 8D draft, MCP ticket tools (`iqs_mcp`) and case
  API; migration 0002 (diagnosis cases, causes, 8D reports; QMS tickets); evaluation
  harness (test split: top-1 1.000, false novelty 0.061 on known causes). ADR-006.
- Harder corpus `dx_corpus_v2` (near-limit magnitudes, two-fault cases, larger dev split).
- **4a–4d** Split-conformal cause sets (LAC, APS, (α, δ) bound), frozen calibration runs
  (migration 0003), cause sets in agent, 8D and API (APS by default, LAC-empty flag);
  evaluation on v2 test (LAC 0.894, APS 0.989 coverage at α = 0.1). ADR-007.
- **5b** Scientist agent: one pre-registered SQL template per cause on the locked DuckDB
  store, BH per case, evidence figures; null check over 1,000 fault-free runs passed for
  every template; evaluation on `sci_eval_v1` (correct cause supported 0.957). Novel cases
  test all 10 causes (post-evaluation change, unmeasured); results stored in
  `diagnosis.hypothesis_tests` (migration 0004). ADR-009.
- **3f (preparation)** NHTSA recalls reader, labelling sheet and checker; NHTSA recalls and
  AI4I 2020 downloaded (approved, SHA-256 in `configs/assets.yaml`); 50-row NHTSA pilot
  labelled (AI-assisted, author-reviewed). Step 6 plan (`docs/notes/step-6.md`).

### Fixed
- The Postgres checkpointer raised `NotImplementedError` under the async agent; it now runs
  the sync saver's methods in a thread (`agent/checkpoint.py`).
- Integration tests: checkpoint tables are cleaned up between tests; the migrations test
  compares with the Alembic head instead of a fixed revision.
- `scripts/check_scientist_null.py`: a loop variable reused with another type (found by
  mypy now that `scripts/` is checked).

## [v0.1-step1] — step 1 (P2 Layer 1: defect detector + demo)

### Added
- **1a** Blueprint Revision 2; GitHub Actions pinned by SHA on Node.js 24 (checkout v7.0.1,
  setup-uv v10.3.3); approval-gated asset allowlist (`configs/assets.yaml`, fetch/import
  scripts with `--approve` and SHA-256 checks); `docs/APPROVALS.md`; compose profile `vision`.
- **1b** MVTec AD adapter (never downloads), split manifests with per-image SHA-256 and
  leakage checks for all 15 categories, preprocessing, synthetic fixtures.
- **1c** CPU PatchCore (anomalib components, preallocated bank, faster greedy k-center),
  metrics, MLflow tracking, train / evaluate / report scripts, training queue.
- **1d** `POST /v1/inspections`, `GET /v1/models`, heatmaps, model registry, VLM interface
  (disabled: field absent), latency benchmark script.
- **1e** Supervised ResNet-18 baseline on a stratified re-split of the test set.
- **1f** Dashboard (home + defect inspection page), dashboard image, extended smoke test.
- **1g** EfficientAD Colab notebook, run bundles with verified import and CPU re-evaluation.
- **1h** Results: PatchCore on all 15 MVTec AD categories (official mean image / pixel AUROC
  0.984 / 0.982; deploy 0.981 / 0.982), supervised baseline (mean 0.849 vs PatchCore 0.977 on
  sup_test), same-seed rerun and reload checks, inspection latency p50 529 ms / p95 560 ms;
  reports `reports/patchcore_mvtec_ad_{official,deploy}.md`; grid / pill investigation (#11, #14).

### Fixed
- Smoke test no longer echoes the API key.
- `docker` workflow: free runner disk space (unused toolchains, `docker system prune`) before
  the build and prune the build cache after it; the PR run had failed with "no space left on device".

## [v0.1-step0] — step 0 (foundation)

### Added
- **0a** uv workspace with six packages (`iqs_common`, `iqs_vision`, `iqs_diagnosis`, `iqs_mcp`,
  `iqs_sim`, `iqs_dashboard`), CPU-only torch index, Linux x86_64 lockfile, repo skeleton.
- **0b** `iqs_common`: typed settings (`IQS_*`, `.env`), structlog JSON logging with secret
  redaction, SQLAlchemy plumbing, UUIDv7 / deterministic IDs, taxonomy model, event envelopes.
- **0c** Cause taxonomy v0.1.0 (10 causes), config test, AI4I labelling guide.
- **0d** Docker Compose with PostgreSQL 16 + pgvector 0.8.7 and Neo4j 5.26 (pinned digests,
  localhost-only ports, single source for credentials); Alembic baseline (`vector`, four schemas,
  `platform.events` outbox); `OutboxEvent` model; Makefile; integration tests with testcontainers.
- **0e** `iqs_common.api` (extra `iqs-common[api]`): `/health`, `/ready`, API-key protected
  `/v1`, `/v1/capabilities`, request IDs, CORS. Vision (:8001) and diagnosis (:8002) app
  factories and Docker images (non-root, healthcheck); compose profile `apps`.
- **0f** GitHub Actions `ci.yml` (pre-commit hooks, unit/API tests with coverage, integration
  tests) and `docker.yml` (image build + compose smoke test); local pre-commit hooks incl.
  detect-secrets; `make check`, `make smoke`.
- **0g** Docs: ARCHITECTURE, IMPLEMENTATION_PLAN, TECHNICAL_DECISIONS (ADR-001–003), EXPERIMENTS,
  TESTING, KNOWN_ISSUES, this changelog.

### Changed
- Postgres is published on host port 5433 (5432 is taken by a Windows PostgreSQL).
- One `mypy` command checks packages, tests and migrations.
