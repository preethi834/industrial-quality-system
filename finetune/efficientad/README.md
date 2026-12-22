# EfficientAD on Kaggle (KNOWN_ISSUES #15)

Trains EfficientAD-S on MVTec AD, `official` protocol, 70,000 steps per category, two categories
at a time (one per GPU), in the fixed order of `configs/vision/efficientad_queue.yaml`.
Read `finetune/README.md` first (privacy rules, phone verification).

| | |
| --- | --- |
| Accelerator | **GPU T4 x2** |
| Input | `mannarupreethi/mvtec-ad-private` (`mvtec_anomaly_detection.tar.xz`, 5.26 GB) |
| Internet | On |
| Downloads | EfficientAD teacher (40 MB) and ImageNette2 (1.56 GB), checksum verified |
| Time | **Estimate, not measured:** setup 15–30 min per session; 1–2 h per category, so 8–15 h for all 15 on two GPUs, i.e. two sessions |
| Output | one `efficientad_<category>.zip` per finished category |

## 1. Create the notebook (once)

1. The commit must be on GitHub. Locally: `git rev-parse origin/feat/kaggle-notebooks` prints the
   40-character hash you need below.
2. kaggle.com → **Create** → **New Notebook** → **File** → **Import Notebook** → upload
   `finetune/efficientad/train_efficientad.ipynb`.
3. Right-hand panel → **Add Input** → **Your Datasets** → `mvtec-ad-private` → **+**.
4. Right-hand panel → **Session options**: **Accelerator** = GPU T4 x2, **Internet** = On.
5. **Share** (top right): it must say **Private**.

## 2. Smoke run

1. In the settings cell set `GIT_COMMIT = "<the hash>"` and `APPROVE_DOWNLOADS = True`. Leave
   `SMOKE = True` and `DONE = []`.
2. **Save Version** → **Save & Run All (Commit)** → **Save**. This runs in the background; you may
   close the browser. Stop the interactive session (power icon) so it does not use quota too.
3. When the version has finished, open it → **Output** → download `efficientad_bottle_smoke.zip`.
4. Locally, in WSL (Windows downloads are under `/mnt/c/Users/<you>/Downloads`):

   ```bash
   nice -n 19 uv run python scripts/import_run_bundle.py <path>/efficientad_bottle_smoke.zip --smoke
   ```

   It must print `"reproduced": true`. The AUROC itself means nothing after 200 steps. The
   smoke model goes to `models/efficientad_smoke/`, apart from real results.

## 3. Real run

1. Set `SMOKE = False`, keep the rest, then **Save Version** → **Save & Run All (Commit)**.
2. The queue starts no new category that would not finish inside 10 h, and stops everything at
   10.75 h, below Kaggle's 12 h limit. Check the remaining weekly quota first: if it is smaller
   than that, add `"--budget-hours", "<hours>"` to `args` in the queue cell (quota minus 1.5 h).
3. The end of the log lists `finished`, `failed` and `not run`.
4. **Output** → download every `efficientad_*.zip`.
5. Next session: put all finished categories in `DONE`, e.g. `DONE = ["bottle", "toothbrush"]`,
   and run again with the same `GIT_COMMIT`.

## 4. Import

```bash
for z in <path>/efficientad_*.zip; do
  case "$z" in *_smoke.zip) continue ;; esac
  nice -n 19 uv run python scripts/import_run_bundle.py "$z"
done
```

Each import checks the bundle, evaluates it again on the CPU and requires the same image AUROC
within 0.005. It needs MVTec AD under `data/raw/mvtec_ad` (or `--data-root <folder>`).

## Reporting rule

The order was committed before the first run and does not change afterwards. If the quota ends
early, exactly the finished categories are reported, as a declared subset; failed and not-run
categories are listed by name. The early categories are the hard ones for PatchCore, so a subset
mean is not compared with 15-category means.

## If something fails

| Message | Do this |
| --- | --- |
| `Settings -> Accelerator -> GPU T4 x2` | choose that accelerator, save the version again |
| `no mvtec_anomaly_detection.tar.xz and no unpacked MVTec AD` | step 1.3 was skipped |
| `images differ from the manifest` | the input is not the original MVTec AD archive |
| `checksum` or `sha256` error | a download was damaged or changed upstream: run again; if it repeats, stop |
| `check-output` error | do not download or share the output; it holds something besides bundles |
