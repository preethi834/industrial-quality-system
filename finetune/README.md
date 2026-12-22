# Cloud GPU notebooks (Kaggle)

Notebooks here only drive the repository's own scripts on a free Kaggle GPU. Each folder has
its notebook, its pinned requirements and a README with the exact steps. Results come back as a
**run bundle** (zip) that `scripts/import_run_bundle.py` verifies and installs locally.

## Rules

- **Keep every notebook private.** MVTec AD is CC BY-NC-SA 4.0: the images stay in the private
  Kaggle dataset `mannarupreethi/mvtec-ad-private` and are only attached as an input.
- `/kaggle/working` (the notebook's output) holds run bundles only. The last cell runs
  `scripts/kaggle_session.py check-output`, which fails if anything else is there.
  One exception: `finetune/lora/build_data.ipynb` writes simulated cases as text, the input of
  the LoRA training notebook.
- Bundles are git-ignored. Never commit, upload or share them.
- No secrets are needed: the repository is public and no download asks for a login.
- Downloads are listed in the `cloud` section of `configs/assets.yaml` (approvals in
  `docs/APPROVALS.md`). They run on Kaggle only and are checked by size and checksum.

## Once, before the first run

1. Kaggle → your avatar → **Settings** → **Phone verification**. Without it, notebooks have
   neither GPU nor internet.
2. Check that the dataset page of `mvtec-ad-private` says **Private**.
3. The weekly GPU quota is shown in the notebook editor and in Settings. Use that figure; the
   time estimates in the READMEs are not measured until a run says so.

## Order of the GPU work

EfficientAD smoke run → EfficientAD → LoRA → inpainting. The LoRA training data is built in a
CPU session (accelerator **None**), which uses no GPU quota.

## After a run

Download the bundle from the notebook's **Output** tab, then:

```bash
uv run python scripts/import_run_bundle.py ~/Downloads/<bundle>.zip
```

The import rejects unexpected or changed members, a commit that is not in the repository, and
runs that used other split manifests or input files than the committed ones.
