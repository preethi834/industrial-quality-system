"""Train and evaluate the small diagnosis model (step 8f; GPU, run on Kaggle).

    python scripts/train_lora.py --data <lora_data_v1> --out-dir /kaggle/working [--smoke]

LoRA on the base model of configs/diagnosis/lora_v1.yaml (half precision, no 4-bit
quantisation: 1.5B parameters fit on a T4). The last epoch is kept; the test split is used
once, after training. Writes one run bundle (kind lora): adapter, metrics and the test-set
predictions, from which scripts/evaluate_lora.py computes the metrics again locally.
The base model comes from `scripts/kaggle_session.py fetch qwen2_5_1_5b_instruct --approve`.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch

from iqs_common.assets import load_assets
from iqs_common.run_bundle import create_run_bundle
from iqs_common.taxonomy import load_taxonomy
from iqs_diagnosis.evaluation.lora import (
    Example,
    LoraConfig,
    Prediction,
    evaluate,
    flat,
    load_examples,
    novel_causes,
    sha256,
)
from iqs_diagnosis.llm.diagnosis_prompt import ANSWER_PREFIX, PROMPT_VERSION, messages

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/diagnosis/lora_v1.yaml"
TAXONOMY = "configs/taxonomy/causes.yaml"
INPUTS = [
    CONFIG,
    TAXONOMY,
    "configs/diagnosis/symptoms.yaml",
    "configs/diagnosis/sim_corpus_v2.yaml",
    "configs/assets.yaml",
]
IGNORE = -100
SMOKE = {"train": 32, "val": 8, "test": 8}


# -- text -> tokens ----------------------------------------------------------------------
def chat(tokenizer: Any, user: str) -> str:
    text = tokenizer.apply_chat_template(messages(user), tokenize=False, add_generation_prompt=True)
    return str(text)


def ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def encode(tokenizer: Any, example: Example, max_tokens: int) -> tuple[list[int], list[int]]:
    """(input ids, labels); only the answer and the end token are learned."""
    prompt = ids(tokenizer, chat(tokenizer, example.user))
    answer = ids(tokenizer, example.target) + [int(tokenizer.eos_token_id)]
    if len(prompt) + len(answer) > max_tokens:
        raise ValueError(f"{example.id}: {len(prompt) + len(answer)} tokens > {max_tokens}")
    return prompt + answer, [IGNORE] * len(prompt) + answer


def pad(rows: Sequence[Sequence[int]], value: int, *, left: bool) -> torch.Tensor:
    width = max(len(r) for r in rows)
    out = []
    for r in rows:
        fill = [value] * (width - len(r))
        out.append(fill + list(r) if left else list(r) + fill)
    return torch.tensor(out)


def left_batch(rows: Sequence[Sequence[int]], pad_id: int, device: str) -> dict[str, torch.Tensor]:
    mask = pad([[1] * len(r) for r in rows], 0, left=True)
    return {
        "input_ids": pad(rows, pad_id, left=True).to(device),
        "attention_mask": mask.to(device),
        "position_ids": (mask.cumsum(1) - 1).clamp(min=0).to(device),
    }


# -- training ----------------------------------------------------------------------------
def answer_loss(causal_lm: Any, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean cross-entropy over the answer tokens. The output layer runs on those positions
    only: logits for whole sequences would not fit on the GPU."""
    hidden = causal_lm.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    ).last_hidden_state
    labels = batch["labels"][:, 1:]
    keep = labels != IGNORE
    logits = causal_lm.lm_head(hidden[:, :-1][keep]).float()
    return torch.nn.functional.cross_entropy(logits, labels[keep])


def batches(
    data: list[tuple[list[int], list[int]]], size: int, pad_id: int, device: str
) -> Iterator[dict[str, torch.Tensor]]:
    for i in range(0, len(data), size):
        rows = data[i : i + size]
        yield {
            "input_ids": pad([r[0] for r in rows], pad_id, left=False).to(device),
            "attention_mask": pad([[1] * len(r[0]) for r in rows], 0, left=False).to(device),
            "labels": pad([r[1] for r in rows], IGNORE, left=False).to(device),
        }


def train(
    model: Any,
    train_data: list[tuple[list[int], list[int]]],
    val_data: list[tuple[list[int], list[int]]],
    cfg: LoraConfig,
    pad_id: int,
    device: str,
) -> list[dict[str, float]]:
    t = cfg.training
    params = [p for p in model.parameters() if p.requires_grad]
    if any(p.dtype != torch.float32 for p in params):
        raise RuntimeError("adapter weights must be float32 for stable mixed-precision training")
    optimizer = torch.optim.AdamW(params, lr=t.learning_rate, weight_decay=0.0)
    micro = math.ceil(len(train_data) / t.batch_size)
    total = t.epochs * math.ceil(micro / t.accumulate)
    warmup = max(1, int(t.warmup_fraction * total))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (
            (s + 1) / warmup
            if s < warmup
            else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup)))
        ),
    )
    cuda = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    lm = model.get_base_model()
    rng = random.Random(t.seed)
    history: list[dict[str, float]] = []
    t0, step = time.perf_counter(), 0
    for epoch in range(1, t.epochs + 1):
        model.train()
        order = list(train_data)
        rng.shuffle(order)
        losses: list[float] = []
        for i, batch in enumerate(batches(order, t.batch_size, pad_id, device), start=1):
            with torch.autocast(device, dtype=torch.float16, enabled=cuda):
                loss = answer_loss(lm, batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is {loss.item()} in epoch {epoch}, batch {i}")
            losses.append(loss.item())
            scaler.scale(loss / t.accumulate).backward()
            if i % t.accumulate and i != micro:
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, t.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            if step % 25 == 0:
                mins = (time.perf_counter() - t0) / 60
                left = mins * (total - step) / step
                recent = sum(losses[-50:]) / len(losses[-50:])
                print(
                    f"step {step}/{total}, loss {recent:.4f}, {mins:.1f} min, {left:.0f} left",
                    flush=True,
                )
        model.eval()
        with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=cuda):
            val_batches = batches(val_data, t.batch_size, pad_id, device)
            val = [answer_loss(lm, b).item() for b in val_batches]
        row = {
            "epoch": float(epoch),
            "train_loss": sum(losses) / len(losses),
            "val_loss": sum(val) / len(val),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
    return history


# -- prediction --------------------------------------------------------------------------
@torch.no_grad()
def rank_causes(
    model: Any, tokenizer: Any, user: str, codes: Sequence[str], device: str
) -> dict[str, float]:
    """P(cause code | case), normalised over the taxonomy: the probability the model gives to
    each code in the first field of its answer."""
    prompt = ids(tokenizer, chat(tokenizer, user))
    # The answer is tokenised on its own, exactly as in training.
    rows = [ids(tokenizer, f'{ANSWER_PREFIX}{c}", ') for c in codes]
    shared = 0
    while len({tuple(r[: shared + 1]) for r in rows}) == 1:
        shared += 1
    keep = max(len(r) for r in rows) - shared + 1
    batch = left_batch([prompt + r for r in rows], int(tokenizer.pad_token_id), device)
    logits = model(**batch, logits_to_keep=keep, use_cache=False).logits
    logp = torch.log_softmax(logits.float(), dim=-1)
    scores = []
    for i, r in enumerate(rows):
        tail = torch.tensor(r[shared:], device=logp.device)
        at = logp[i, -len(tail) - 1 : -1].gather(1, tail[:, None])
        scores.append(at.sum().item())
    p = torch.softmax(torch.tensor(scores, dtype=torch.float64), dim=0).tolist()
    return {c: round(float(x), 6) for c, x in zip(codes, p, strict=True)}


@torch.no_grad()
def write_answers(
    model: Any, tokenizer: Any, users: Sequence[str], cfg: LoraConfig, device: str
) -> list[str]:
    prompts = [ids(tokenizer, chat(tokenizer, u)) for u in users]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [""] * len(prompts)
    size = cfg.generation.batch_size
    for start in range(0, len(order), size):
        chosen = order[start : start + size]
        batch = left_batch([prompts[i] for i in chosen], int(tokenizer.pad_token_id), device)
        batch.pop("position_ids")  # generate() derives them from the attention mask
        done = model.generate(
            **batch,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            max_new_tokens=cfg.generation.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        new = done[:, batch["input_ids"].shape[1] :]
        texts = tokenizer.batch_decode(new, skip_special_tokens=True)
        for i, text in zip(chosen, texts, strict=True):
            out[i] = text
        print(f"answers {min(start + size, len(order))}/{len(order)}", flush=True)
    return out


def predict(
    model: Any,
    tokenizer: Any,
    examples: Sequence[Example],
    codes: Sequence[str],
    cfg: LoraConfig,
    device: str,
) -> tuple[list[Prediction], float]:
    model.eval()
    probabilities, base = [], []
    for n, e in enumerate(examples, start=1):
        probabilities.append(rank_causes(model, tokenizer, e.user, codes, device))
        with model.disable_adapter():
            base.append(rank_causes(model, tokenizer, e.user, codes, device))
        if n % 50 == 0:
            print(f"ranked {n}/{len(examples)}", flush=True)
    t0 = time.perf_counter()
    texts = write_answers(model, tokenizer, [e.user for e in examples], cfg, device)
    seconds = (time.perf_counter() - t0) / len(examples)
    rows = [
        Prediction(id=e.id, text=t, probabilities=p, base_probabilities=b)
        for e, t, p, b in zip(examples, texts, probabilities, base, strict=True)
    ]
    return rows, seconds


# -- main --------------------------------------------------------------------------------
def load_data(folder: Path, cfg: LoraConfig) -> tuple[dict[str, list[Example]], dict[str, str]]:
    meta = json.loads((folder / "data.json").read_text(encoding="utf-8"))
    if meta["version"] != cfg.version:
        raise ValueError(f"data version {meta['version']} != {cfg.version}")
    out, hashes = {}, {}
    for split in ("train", "val", "test"):
        path = folder / f"{split}.jsonl"
        hashes[split] = sha256(path.read_bytes())
        if hashes[split] != meta["splits"][split]["sha256"]:
            raise ValueError(f"{path} was changed after it was built")
        out[split] = load_examples(path)
    if hashes["test"] != cfg.data.test.sha256:
        raise ValueError("the test examples are not the ones pinned in the config")
    return out, hashes


def attach_adapter(base: Any, cfg: LoraConfig) -> Any:
    from peft import LoraConfig as PeftConfig
    from peft import get_peft_model

    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_config = PeftConfig(
        task_type="CAUSAL_LM",
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=list(cfg.lora.target_modules),
    )
    return get_peft_model(base, peft_config)


def run(
    cfg: LoraConfig,
    data: dict[str, list[Example]],
    model_dir: Path,
    out: Path,
    base_name: str,
    base_revision: str,
) -> tuple[list[Prediction], list[dict[str, float]], dict[str, str]]:
    """Train, predict and save the adapter to ``out/adapter``."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(cfg.training.seed)
    torch.manual_seed(cfg.training.seed)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    base: Any = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.float16 if device == "cuda" else torch.float32,
        local_files_only=True,
    )
    base = base.to(device)
    model = attach_adapter(base, cfg)
    model.print_trainable_parameters()
    limit = cfg.training.max_tokens
    t0 = time.perf_counter()
    history = train(
        model,
        [encode(tokenizer, e, limit) for e in data["train"]],
        [encode(tokenizer, e, limit) for e in data["val"]],
        cfg,
        int(tokenizer.pad_token_id),
        device,
    )
    minutes = (time.perf_counter() - t0) / 60
    codes = load_taxonomy(ROOT / TAXONOMY).leaf_codes
    predictions, seconds = predict(model, tokenizer, data["test"], codes, cfg, device)
    model.save_pretrained(out / "adapter", safe_serialization=True)
    # The saved config would name the temporary folder of this session.
    path = out / "adapter/adapter_config.json"
    saved = json.loads(path.read_text())
    saved.update(base_model_name_or_path=base_name, revision=base_revision)
    path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if device == "cuda" else "none",
        "train_minutes": f"{minutes:.1f}",
        "seconds_per_answer_batched": f"{seconds:.2f}",
    }
    return predictions, history, env


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="folder written by build_lora_data.py")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--models-root", type=Path, default=ROOT)
    p.add_argument("--smoke", action="store_true", help="a few cases, one epoch; not a result")
    args = p.parse_args(argv)
    cfg = LoraConfig.load(ROOT / CONFIG)
    data, hashes = load_data(args.data, cfg)
    if args.smoke:
        data = {k: v[: SMOKE[k]] for k, v in data.items()}
        cfg = cfg.model_copy(update={"training": cfg.training.model_copy(update={"epochs": 1})})
    asset = load_assets(ROOT / "configs/assets.yaml").cloud_asset(cfg.base_model)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    taxonomy = load_taxonomy(ROOT / TAXONOMY)
    name = "diagnosis_" + cfg.version + ("_smoke" if args.smoke else "")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        predictions, history, env = run(
            cfg,
            data,
            args.models_root / asset.target,
            out,
            asset.base_url.removeprefix("https://huggingface.co/"),
            asset.revision,
        )
        metrics = evaluate(predictions, data["test"], taxonomy, novel_causes(cfg, taxonomy))
        numbers = {**flat(metrics), "final_val_loss": history[-1]["val_loss"]}
        report = {"metrics": numbers, "history": history, "data_sha256": hashes}
        (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        lines = [json.dumps(r.model_dump(mode="json"), sort_keys=True) for r in predictions]
        (out / "predictions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        members = [
            "adapter/adapter_model.safetensors",
            "adapter/adapter_config.json",
            "metrics.json",
            "predictions.jsonl",
        ]
        bundle = create_run_bundle(
            args.out_dir / f"{name}.zip",
            {m: out / m for m in members},
            kind="lora",
            name=name,
            git_commit=commit,
            repo_root=ROOT,
            inputs=INPUTS,
            config={
                **cfg.model_dump(mode="json"),
                "prompt_version": PROMPT_VERSION,
                "data_sha256": hashes,
                "n_train": len(data["train"]),
            },
            metrics=numbers,
            environment=env,
        )
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(json.dumps({"bundle": str(bundle)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
