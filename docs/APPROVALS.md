# Approvals

Every approved download, paid call or cloud-GPU job (blueprint Rev 2, §3.9). The allowlist with
checksums is `configs/assets.yaml`; this file records who approved what and why.

| Date | Item | Size | Licence | Purpose | Approved by |
| --- | --- | --- | --- | --- | --- |
| 2026-11-19 | MVTec AD full archive `mvtec_anomaly_detection.tar.xz` (downloaded by hand to Windows Downloads, imported with `scripts/download_dataset.py`) | ≈ 4.9 GB | CC BY-NC-SA 4.0 | Step 1 detector training / evaluation | owner (chat, step 1 plan D1) |
| 2026-11-19 | `timm/wide_resnet50_2.tv_in1k` `model.safetensors` @ `343c5fa5` | 275.8 MB | BSD-3-Clause | PatchCore backbone | owner (chat) |
| 2026-11-19 | `timm/resnet18.a1_in1k` `model.safetensors` @ `491b427b` | 46.8 MB | Apache-2.0 | Supervised baseline | owner (chat) |
| 2026-11-19 | actionlint 1.7.12 `linux_amd64` binary (checksum verified) → `~/.local/bin` | 2.4 MB | MIT | Lint GitHub workflows locally | owner (chat) |
| 2026-11-21 | NHTSA recalls `FLAT_RCL_POST_2010.zip` from `static.nhtsa.gov/odi/ffdd/rcl/`, fetched 2026-11-21T09:38Z → `data/raw/nhtsa/`, unzipped (`FLAT_RCL_POST_2010.txt`, 314.2 MB). SHA-256 zip `7ee746b44009941e3da5fc0ae9a36410ba122bb5c4559482ce1a5c479d9729b1`, txt `c2237f4cc630db490402afd7951b1f21efadeb25aefe766176909d98d4335b56` <!-- pragma: allowlist secret --> | 14,907,455 B | U.S. government work (public domain) | Step 3f recall labelling (pilot sheet) | owner (chat, step 3f) |
| 2026-11-21 | AI4I 2020 (UCI 601) `ai4i+2020+predictive+maintenance+dataset.zip` → `data/raw/ai4i/`, unzipped (`ai4i2020.csv`). SHA-256 zip `f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252`, csv `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` <!-- pragma: allowlist secret --> | 522,170 B | CC BY 4.0 | Step 3 Bayesian network / AI4I ingestion | owner (chat, step 3f) |
| 2026-11-21 | detect-secrets exclude extended to `eval_sets/diagnosis/nhtsa/[a-z0-9_]+\.manifest\.json` (sheet manifests hold the source SHA-256) | — | — | Commit NHTSA labelling sheets | owner (chat, confirmed edit) |
| 2026-11-21 | VisA `VisA_20220922.tar` (curl from the S3 URL into `data/raw/archives/`; SHA-256 `2eb8690c…f362` = anomalib 2.7.0's, size 1,929,840,640 B = S3 Content-Length); only `cashew`, `pipe_fryum`, `split_csv`, `LICENSE-DATASET` extracted (`--only`) | 1.93 GB | CC BY 4.0 | Step 2 hard benchmark (≥ 2 VisA categories) | owner (chat, step 2 G1/G2, A1) |
| 2026-11-21 | MVTec AD 2 `vial.tar.gz` (downloaded by hand to Windows Downloads; SHA-256 `002d8671…d9ec` **measured by us**, MVTec publishes none per category) | 812 MB | CC BY-NC-SA 4.0 | Step 2 hard benchmark + real lighting-shift test | owner (chat, step 2 A2, G2, N3) |
| 2026-11-21 | MVTec AD 2 `fruit_jelly.tar.gz` (as above; SHA-256 `6ae4f379…8a2c` measured by us) | 1.29 GB | CC BY-NC-SA 4.0 | as above | owner (chat, step 2 A2, G2, N3) |
| 2026-11-21 | `scipy` as a direct dependency of `iqs-vision` (already locked via scikit-learn; `uv.lock` diff metadata-only, 2 lines, 240 packages before and after) | 0 B new | BSD-3-Clause | Beta / binomial distributions for the conformal bounds | owner (chat, step 2 A3) |

### Kaggle sessions only

Approved 2026-12-22 by the owner (chat, plan for the cloud GPU work). Nothing here is
downloaded to the development machine: `scripts/kaggle_session.py fetch` refuses outside Kaggle.
Per-file sizes and checksums are in the `cloud` section of `configs/assets.yaml`. SHA-256 for
weights and archives; Hugging Face publishes none for small text files (configs, tokenizer),
which are pinned by their git blob id at the revision.

| Item | Revision | Size | SHA-256 of the weights / archive | Licence | Purpose |
| --- | --- | --- | --- | --- | --- |
| EfficientAD teacher, anomalib `efficientad_pretrained_weights.zip` | release tag `efficientad_pretrained_weights` | 39,960,466 B | `c09aeaa2…684a` | Apache-2.0 (anomalib repository) | EfficientAD training (#15) |
| ImageNette2 `imagenette2.tgz` (fast.ai) | none upstream; pinned by checksum | 1,557,161,267 B | `6cbfac23…4efd` | ImageNet terms (non-commercial research) | EfficientAD penalty loss (#15) |
| `stable-diffusion-v1-5/stable-diffusion-inpainting`, fp16 files without the safety checker | `8a4288a7` | 2,134,223,289 B | UNet `24b788b4…2af9`, text encoder `77795e20…ef4e`, VAE `4fbcf0eb…dd7c` | CreativeML OpenRAIL-M | Counterfactual images (8g) |
| `Qwen/Qwen2.5-1.5B-Instruct` | `989aa798` | 3,098,967,011 B | `dd924a11…d3ee` | Apache-2.0 | Base model for the diagnosis adapter (8f) |

Also approved: the 8g run bundle may hold generated pixels inside the defect mask. Bundles stay
git-ignored and are never committed or published (MVTec AD, CC BY-NC-SA 4.0).

Not approved (declined 2026-11-21): NHTSA complaints flat files (`FLAT_CMPL.zip`, 377 MB) — not needed for labelling.
