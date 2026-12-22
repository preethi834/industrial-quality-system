# Counterfactual inpainting on Kaggle (step 8g)

Repairs 60 frozen defects (4 per MVTec AD category) with Stable Diffusion v1.5 inpainting. The
question: does PatchCore accept the repaired part, and is diffusion better than plain OpenCV
inpainting on the same images? Set, prompts and settings are fixed in
`configs/vision/counterfactual.yaml`. Read `finetune/README.md` first (privacy rules).

| | |
| --- | --- |
| Accelerator | **GPU T4 x2** (one GPU is used) |
| Inputs | `mannarupreethi/mvtec-ad-private`; optional: your private dataset with the predicted masks |
| Internet | On |
| Download | `sd15_inpainting`, 2.13 GB, checksum verified (CreativeML OpenRAIL-M) |
| Time | **Estimate, not measured:** setup 15–30 min, then about 10 s per image: 10 min for the ground-truth masks, 20 min for both mask types |
| Output | one `counterfactual_v1.zip` |

**What leaves Kaggle:** generated pixels inside the dilated defect mask, and scores. Everything
outside the mask is transparent and empty. The bundle stays git-ignored and is never published.

**Two results, reported separately**

- *Ground-truth masks* (main): how good is the repair when the defect area is known?
- *Predicted masks*: PatchCore's own anomaly map above its threshold, as in production, where no
  ground truth exists.

## 1. Upload the predicted masks (once, optional)

The file holds 60 binary masks and no image pixels. It already exists on the development machine
as `data/interim/counterfactual/counterfactual_predicted_masks_v1.json`; to make it again:

```bash
nice -n 19 uv run python scripts/make_counterfactual_set.py masks --local-root <repo with data/raw and models/>
```

kaggle.com → **Create** → **New Dataset** → upload that one file → title
`iqs-counterfactual-masks` → visibility **Private** → **Create**. The notebook checks its SHA-256
against the config. Without this dataset only the main result is produced.

## 2. Create the notebook (once)

1. **Create** → **New Notebook** → **File** → **Import Notebook** → upload
   `finetune/inpainting/inpaint.ipynb`.
2. **Add Input** → **Your Datasets** → `mvtec-ad-private`, and `iqs-counterfactual-masks` if you
   made it.
3. **Session options**: **Accelerator** = GPU T4 x2, **Internet** = On.
4. **Share**: it must say **Private**.

## 3. Smoke run, then the real run

1. Settings cell: `GIT_COMMIT = "<full hash>"`, `APPROVE_DOWNLOADS = True`, `SMOKE = True`.
2. **Save Version** → **Save & Run All (Commit)**; then stop the interactive session.
3. If the log ends with `ok counterfactual_v1_smoke.zip`, set `SMOKE = False` and save again.
4. **Output** → download `counterfactual_v1.zip`. The smoke bundle is not needed.

Run it once. Do not change prompts or seeds after seeing results; a new version needs a new
`version` in the config.

## 4. Import and score locally (CPU)

```bash
nice -n 19 uv run python scripts/import_run_bundle.py <path>/counterfactual_v1.zip
nice -n 19 uv run python scripts/evaluate_counterfactual.py --local-root <repo with data/raw and models/>
```

The second command runs the OpenCV baseline, pastes both repairs into your own copy of the images
and scores them with PatchCore. It writes `reports/counterfactual_mvtec.json` and `.md`: numbers
only, no images.

## If something fails

| Message | Do this |
| --- | --- |
| `no predicted masks: main result only` | fine, or add the second dataset (step 1) |
| `sha256` error for the masks file | the file was changed or made again: upload the original |
| `images differ from the manifests` | the input is not the original MVTec AD archive |
| `CUDA out of memory` | another process uses the GPU: stop other sessions, run again |
| `does not cover the frozen set` | a smoke bundle was scored: import the full one |
