import argparse
import gc
import math
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from cs336_alignment.dpo import ALPACA_PROMPT_PATH
from cs336_alignment.look_at_hh import load_hh

REPO_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.exists():
        return None
    ckpts = []
    for p in output_dir.iterdir():
        if p.is_dir() and p.name.startswith("step_") and (p / "training_state.pt").exists():
            try:
                step = int(p.name.removeprefix("step_"))
                ckpts.append((step, p))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def cleanup_old_checkpoints(output_dir: Path, keep_last_n: int):
    if keep_last_n <= 0 or not output_dir.exists():
        return
    ckpts = []
    for p in output_dir.iterdir():
        if p.is_dir() and p.name.startswith("step_") and (p / "training_state.pt").exists():
            try:
                step = int(p.name.removeprefix("step_"))
                ckpts.append((step, p))
            except ValueError:
                continue
    ckpts.sort(key=lambda x: x[0])
    for _, old_dir in ckpts[:-keep_last_n]:
        shutil.rmtree(old_dir, ignore_errors=True)


def save_checkpoint(
    ckpt_dir: Path,
    model,
    tokenizer,
    optimizer,
    optimizer_step: int,
    batch_idx: int,
    best_val_acc: float,
    wandb_run_id: str | None,
):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    state = {
        "optimizer": optimizer.state_dict(),
        "optimizer_step": optimizer_step,
        "batch_idx": batch_idx,
        "best_val_acc": best_val_acc,
        "wandb_run_id": wandb_run_id,
        "py_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }
    tmp_path = ckpt_dir / "training_state.pt.tmp"
    final_path = ckpt_dir / "training_state.pt"
    torch.save(state, tmp_path)
    tmp_path.replace(final_path)


def encode_one(
    tokenizer,
    template: str,
    prompt: str,
    response: str,
    max_length: int,
) -> list[int]:
    text = template.format(instruction=prompt, response=response)
    ids = tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
    )
    if len(ids) > 0 and ids[-1] != tokenizer.eos_token_id and len(ids) < max_length:
        ids.append(tokenizer.eos_token_id)
    return ids


def collate_dpo_batch(
    batch_examples: list[dict],
    tokenizer,
    template: str,
    max_length: int,
    batch_ref_diffs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor | None] | None:
    """将 B 条 (chosen, rejected) 拼成 [2B, T] 的 right-padded batch。"""
    chosen_seqs: list[list[int]] = []
    rejected_seqs: list[list[int]] = []
    valid_indices: list[int] = []

    for idx, ex in enumerate(batch_examples):
        c_ids = encode_one(tokenizer, template, ex["instruction"], ex["chosen"], max_length)
        r_ids = encode_one(tokenizer, template, ex["instruction"], ex["rejected"], max_length)
        if len(c_ids) < 2 or len(r_ids) < 2:
            continue
        chosen_seqs.append(c_ids)
        rejected_seqs.append(r_ids)
        valid_indices.append(idx)

    num_pairs = len(chosen_seqs)
    if num_pairs == 0:
        return None

    all_seqs = chosen_seqs + rejected_seqs
    max_len = max(len(s) for s in all_seqs)
    pad_id = tokenizer.pad_token_id

    input_ids = torch.full((2 * num_pairs, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((2 * num_pairs, max_len), dtype=torch.long)

    for i, seq in enumerate(all_seqs):
        seq_len = len(seq)
        input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :seq_len] = 1

    valid_ref_diffs = (
        batch_ref_diffs[valid_indices] if batch_ref_diffs is not None else None
    )
    return input_ids, attention_mask, num_pairs, valid_ref_diffs


def batched_sequence_logprob(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    inputs = input_ids[:, :-1]
    labels = input_ids[:, 1:]
    attn_mask = attention_mask[:, :-1]
    label_mask = attention_mask[:, 1:].float()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        logits = model(input_ids=inputs, attention_mask=attn_mask).logits

    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return (token_log_probs * label_mask).sum(dim=-1)


@torch.inference_mode()
def precompute_ref_diffs(
    model_path: str,
    examples: list[dict],
    tokenizer,
    template: str,
    max_length: int,
    batch_size: int,
    attn_implementation: str,
    device: str,
) -> torch.Tensor:
    """用冻结的 bf16 lm_ref 一次性预计算每条样本的 ref_chosen_logp - ref_rejected_logp。"""
    lm_ref = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
    ).to(device)
    lm_ref.eval()
    lm_ref.requires_grad_(False)

    ref_diffs = torch.zeros(len(examples), dtype=torch.float32)
    t0 = time.perf_counter()

    for start in range(0, len(examples), batch_size):
        end = min(start + batch_size, len(examples))
        sub = examples[start:end]

        chosen_seqs = []
        rejected_seqs = []
        valid_offsets = []
        for offset, ex in enumerate(sub):
            c_ids = encode_one(tokenizer, template, ex["instruction"], ex["chosen"], max_length)
            r_ids = encode_one(tokenizer, template, ex["instruction"], ex["rejected"], max_length)
            if len(c_ids) < 2 or len(r_ids) < 2:
                continue
            chosen_seqs.append(c_ids)
            rejected_seqs.append(r_ids)
            valid_offsets.append(offset)

        num_pairs = len(chosen_seqs)
        if num_pairs == 0:
            continue

        all_seqs = chosen_seqs + rejected_seqs
        max_len = max(len(s) for s in all_seqs)
        pad_id = tokenizer.pad_token_id
        input_ids = torch.full((2 * num_pairs, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((2 * num_pairs, max_len), dtype=torch.long)
        for i, seq in enumerate(all_seqs):
            L = len(seq)
            input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :L] = 1

        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)

        ref_logps = batched_sequence_logprob(lm_ref, input_ids, attention_mask)
        diffs = (ref_logps[:num_pairs] - ref_logps[num_pairs:]).cpu()
        for k, offset in enumerate(valid_offsets):
            ref_diffs[start + offset] = diffs[k]

        if (end % (batch_size * 100) == 0) or end == len(examples):
            elapsed = time.perf_counter() - t0
            print(f"Precomputing ref_diffs: {end}/{len(examples)} ({elapsed:.1f}s)")

    # 算完立刻释放 lm_ref 显存，腾给 fp32 主权重训练
    del lm_ref
    gc.collect()
    torch.cuda.empty_cache()
    return ref_diffs


def compute_batched_dpo_with_ref(
    lm,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    num_pairs: int,
    ref_diff: torch.Tensor,
    beta: float,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    input_ids = input_ids.to(device, non_blocking=True)
    attention_mask = attention_mask.to(device, non_blocking=True)
    ref_diff = ref_diff.to(device, non_blocking=True)

    policy_logps = batched_sequence_logprob(lm, input_ids, attention_mask)
    policy_diff = policy_logps[:num_pairs] - policy_logps[num_pairs:]
    margins = beta * (policy_diff - ref_diff)
    losses = -F.logsigmoid(margins)
    return losses, margins


@torch.inference_mode()
def evaluate(
    lm,
    val_examples: list[dict],
    val_ref_diffs: torch.Tensor,
    tokenizer,
    template: str,
    beta: float,
    max_length: int,
    eval_batch_size: int,
    device: str,
) -> tuple[float, float, float]:
    lm.eval()
    total_loss = 0.0
    total_margin = 0.0
    total_correct = 0
    count = 0

    for start in range(0, len(val_examples), eval_batch_size):
        end = min(start + eval_batch_size, len(val_examples))
        collated = collate_dpo_batch(
            val_examples[start:end],
            tokenizer,
            template,
            max_length,
            batch_ref_diffs=val_ref_diffs[start:end],
        )
        if collated is None:
            continue
        input_ids, attention_mask, num_pairs, ref_diff = collated
        losses, margins = compute_batched_dpo_with_ref(
            lm, input_ids, attention_mask, num_pairs, ref_diff, beta, device
        )
        total_loss += losses.sum().item()
        total_margin += margins.sum().item()
        total_correct += (margins > 0.0).sum().item()
        count += num_pairs

    lm.train()
    return total_loss / count, total_correct / count, total_margin / count


def train(args):
    device = "cuda"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 0. 解析是否断点续训
    resume_dir: Path | None = None
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint == "auto":
            resume_dir = find_latest_checkpoint(output_dir)
            if resume_dir is not None:
                print(f"Auto-resuming from latest checkpoint: {resume_dir}")
            else:
                print("No existing checkpoint found; starting from scratch.")
        else:
            resume_dir = Path(args.resume_from_checkpoint)
            if not (resume_dir / "training_state.pt").exists():
                raise FileNotFoundError(
                    f"Checkpoint state not found: {resume_dir / 'training_state.pt'}"
                )
            print(f"Resuming from checkpoint: {resume_dir}")

    # 固定随机种子，保证续训时 train/val 划分与数据顺序完全一致
    set_seed(args.seed)

    # 1. 加载 HH 数据并划分 train / val
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    all_examples = load_hh(data_dir)
    random.shuffle(all_examples)

    val_examples = all_examples[: args.val_size]
    train_examples = all_examples[args.val_size :]
    if args.max_train_examples is not None:
        train_examples = train_examples[: args.max_train_examples]

    num_train = len(train_examples)
    num_batches = math.ceil(num_train / args.batch_size)
    num_update_steps = math.ceil(num_batches / args.gradient_accumulation_steps)
    effective_batch_size = args.batch_size * args.gradient_accumulation_steps

    print(
        f"Loaded HH single-turn dataset: train={num_train}, val={len(val_examples)} | "
        f"batch_size={args.batch_size} x grad_accum={args.gradient_accumulation_steps} "
        f"(effective_bs={effective_batch_size}), total_steps={num_update_steps}"
    )

    template = ALPACA_PROMPT_PATH.read_text(encoding="utf-8").strip()

    # 2. tokenizer
    lm_load_path = str(resume_dir) if resume_dir is not None else args.model_path
    tokenizer = AutoTokenizer.from_pretrained(lm_load_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. 预计算（或复用缓存的）ref_diffs，算完释放 lm_ref 显存
    ref_cache_path = output_dir / "ref_diffs.pt"
    ref_meta = {
        "model_path": args.model_path,
        "data_dir": str(data_dir),
        "max_length": args.max_length,
        "val_size": args.val_size,
        "max_train_examples": args.max_train_examples,
        "seed": args.seed,
    }
    train_ref_diffs = None
    val_ref_diffs = None
    if ref_cache_path.exists():
        cached = torch.load(ref_cache_path, map_location="cpu", weights_only=False)
        if cached.get("meta") == ref_meta:
            train_ref_diffs = cached["train_ref_diffs"]
            val_ref_diffs = cached["val_ref_diffs"]
            print(f"Loaded cached ref_diffs from {ref_cache_path}")

    if train_ref_diffs is None or val_ref_diffs is None:
        print("Precomputing reference model log-prob diffs (will free lm_ref afterwards)...")
        combined = val_examples + train_examples
        all_ref_diffs = precompute_ref_diffs(
            model_path=args.model_path,
            examples=combined,
            tokenizer=tokenizer,
            template=template,
            max_length=args.max_length,
            batch_size=args.ref_batch_size,
            attn_implementation=args.attn_implementation,
            device=device,
        )
        val_ref_diffs = all_ref_diffs[: len(val_examples)]
        train_ref_diffs = all_ref_diffs[len(val_examples) :]
        tmp_ref = output_dir / "ref_diffs.pt.tmp"
        torch.save(
            {
                "meta": ref_meta,
                "train_ref_diffs": train_ref_diffs,
                "val_ref_diffs": val_ref_diffs,
            },
            tmp_ref,
        )
        tmp_ref.replace(ref_cache_path)
        print(f"Saved ref_diffs cache to {ref_cache_path}")

    # 4. 加载 fp32 主权重 lm（前向走 bf16 autocast，彻底避免 bf16 小 lr 更新被吞）
    lm = AutoModelForCausalLM.from_pretrained(
        lm_load_path,
        torch_dtype=torch.float32,
        attn_implementation=args.attn_implementation,
    ).to(device)
    lm.config.use_cache = False
    if args.gradient_checkpointing:
        lm.gradient_checkpointing_enable()
    lm.train()

    # 5. optimizer（默认 rmsprop；支持 rmsprop8bit / adamw8bit 省 ~5GB 显存）
    if args.optimizer == "rmsprop":
        optimizer = torch.optim.RMSprop(lm.parameters(), lr=args.lr)
    elif args.optimizer == "rmsprop8bit":
        import bitsandbytes as bnb
        optimizer = bnb.optim.RMSprop8bit(lm.parameters(), lr=args.lr)
    elif args.optimizer == "adamw8bit":
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(lm.parameters(), lr=args.lr)
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")
    optimizer.zero_grad()

    optimizer_step = 0
    last_batch_idx = -1
    best_val_acc = -1.0
    wandb_run_id: str | None = None

    if resume_dir is not None:
        state = torch.load(
            resume_dir / "training_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        optimizer.load_state_dict(state["optimizer"])
        optimizer_step = state["optimizer_step"]
        last_batch_idx = state["batch_idx"]
        best_val_acc = state.get("best_val_acc", -1.0)
        wandb_run_id = state.get("wandb_run_id")
        if state.get("py_rng_state") is not None:
            random.setstate(state["py_rng_state"])
        if state.get("torch_rng_state") is not None:
            torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        print(
            f"Restored state: optimizer_step={optimizer_step}, "
            f"best_val_acc={best_val_acc:.4f}, skipping batches <= {last_batch_idx}"
        )

    # 6. wandb
    wandb = None
    if args.use_wandb:
        import wandb as _wandb

        wandb = _wandb
        wandb_kwargs = {
            "project": args.wandb_project,
            "name": args.wandb_run_name,
            "entity": args.wandb_entity,
            "config": vars(args),
        }
        if wandb_run_id is not None:
            wandb_kwargs["id"] = wandb_run_id
            wandb_kwargs["resume"] = "allow"
        run = wandb.init(**wandb_kwargs)
        wandb_run_id = run.id

    # 7. step 0 初始验证（仅从头训练时跑一次，验证初始 loss≈0.693、acc≈0.50）
    if optimizer_step == 0:
        val_loss, val_acc, val_margin = evaluate(
            lm,
            val_examples,
            val_ref_diffs,
            tokenizer,
            template,
            args.beta,
            args.max_length,
            args.eval_batch_size,
            device,
        )
        print(
            f"step=0 val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f} val_margin={val_margin:.4f}"
        )
        if args.use_wandb:
            wandb.log(
                {
                    "val/loss": val_loss,
                    "val/reward_acc": val_acc,
                    "val/margin": val_margin,
                },
                step=0,
            )

    # 8. Mini-batch 混合精度 DPO 训练（1 epoch）
    accum_loss = 0.0
    accum_margin = 0.0
    accum_correct = 0
    accum_count = 0
    step_start_time = time.perf_counter()

    for batch_idx in range(num_batches):
        if batch_idx <= last_batch_idx:
            continue

        b_start = batch_idx * args.batch_size
        b_end = min(b_start + args.batch_size, num_train)

        window_start_batch = (
            batch_idx // args.gradient_accumulation_steps
        ) * args.gradient_accumulation_steps
        window_end_batch = min(
            window_start_batch + args.gradient_accumulation_steps,
            num_batches,
        )
        window_total_examples = (
            min(window_end_batch * args.batch_size, num_train)
            - window_start_batch * args.batch_size
        )

        collated = collate_dpo_batch(
            train_examples[b_start:b_end],
            tokenizer,
            template,
            args.max_length,
            batch_ref_diffs=train_ref_diffs[b_start:b_end],
        )
        if collated is not None:
            input_ids, attention_mask, num_pairs, ref_diff = collated
            losses, margins = compute_batched_dpo_with_ref(
                lm, input_ids, attention_mask, num_pairs, ref_diff, args.beta, device
            )
            (losses.sum() / window_total_examples).backward()

            accum_loss += losses.sum().item()
            accum_margin += margins.sum().item()
            accum_correct += (margins > 0.0).sum().item()
            accum_count += num_pairs

        is_step_boundary = (
            (batch_idx + 1) % args.gradient_accumulation_steps == 0
            or (batch_idx + 1) == num_batches
        )

        if is_step_boundary and accum_count > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                lm.parameters(),
                args.max_grad_norm,
            )
            optimizer.step()
            optimizer.zero_grad()

            optimizer_step += 1

            step_loss = accum_loss / accum_count
            step_acc = accum_correct / accum_count
            step_margin = accum_margin / accum_count
            grad_norm_val = (
                grad_norm.item()
                if isinstance(grad_norm, torch.Tensor)
                else float(grad_norm)
            )
            step_sec = time.perf_counter() - step_start_time
            step_start_time = time.perf_counter()

            accum_loss = 0.0
            accum_margin = 0.0
            accum_correct = 0
            accum_count = 0

            if optimizer_step % args.log_every == 0:
                print(
                    f"step={optimizer_step}/{num_update_steps} "
                    f"train_loss={step_loss:.4f} "
                    f"train_acc={step_acc:.4f} "
                    f"margin={step_margin:.4f} "
                    f"grad_norm={grad_norm_val:.4f} "
                    f"({step_sec:.1f}s/step)"
                )
                if args.use_wandb:
                    wandb.log(
                        {
                            "train/loss": step_loss,
                            "train/reward_acc": step_acc,
                            "train/margin": step_margin,
                            "train/grad_norm": grad_norm_val,
                        },
                        step=optimizer_step,
                    )

            if optimizer_step % args.eval_every == 0:
                val_loss, val_acc, val_margin = evaluate(
                    lm,
                    val_examples,
                    val_ref_diffs,
                    tokenizer,
                    template,
                    args.beta,
                    args.max_length,
                    args.eval_batch_size,
                    device,
                )
                print(
                    f"step={optimizer_step} val_loss={val_loss:.4f} "
                    f"val_acc={val_acc:.4f} val_margin={val_margin:.4f}"
                )
                if args.use_wandb:
                    wandb.log(
                        {
                            "val/loss": val_loss,
                            "val/reward_acc": val_acc,
                            "val/margin": val_margin,
                        },
                        step=optimizer_step,
                    )
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_dir = output_dir / "best_model"
                    best_dir.mkdir(parents=True, exist_ok=True)
                    lm.save_pretrained(best_dir)
                    tokenizer.save_pretrained(best_dir)
                    print(
                        f"New best val_acc={best_val_acc:.4f}! Saved to {best_dir}"
                    )

            if args.save_every > 0 and optimizer_step % args.save_every == 0:
                ckpt_dir = output_dir / f"step_{optimizer_step}"
                save_checkpoint(
                    ckpt_dir=ckpt_dir,
                    model=lm,
                    tokenizer=tokenizer,
                    optimizer=optimizer,
                    optimizer_step=optimizer_step,
                    batch_idx=batch_idx,
                    best_val_acc=best_val_acc,
                    wandb_run_id=wandb_run_id,
                )
                cleanup_old_checkpoints(output_dir, args.keep_last_n_checkpoints)
                print(f"Saved checkpoint to {ckpt_dir}")

    # 9. final validation
    val_loss, val_acc, val_margin = evaluate(
        lm,
        val_examples,
        val_ref_diffs,
        tokenizer,
        template,
        args.beta,
        args.max_length,
        args.eval_batch_size,
        device,
    )
    print(
        f"final_val_loss={val_loss:.4f} "
        f"final_val_acc={val_acc:.4f} final_val_margin={val_margin:.4f}"
    )
    if args.use_wandb:
        wandb.log(
            {
                "val/loss": val_loss,
                "val/reward_acc": val_acc,
                "val/margin": val_margin,
            },
            step=optimizer_step,
        )

    # 10. save final model
    lm.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved final DPO model to {output_dir}")

    if args.use_wandb:
        wandb.finish()


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="SFT 模型目录或 HF repo ID（如 HuggingFaceTB/SmolLM2-1.7B-SFT-Only）",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/hh",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-6,
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["rmsprop", "rmsprop8bit", "adamw8bit"],
        default="rmsprop",
        help="rmsprop8bit / adamw8bit 需要 pip install bitsandbytes，可为 fp32 1.7B 省 ~5GB 显存",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="训练 microbatch 的偏好对数（一次前向共 2*batch_size 条序列）",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=2,
        help="验证时每次并行计算的偏好对数",
    )
    parser.add_argument(
        "--ref_batch_size",
        type=int,
        default=4,
        help="预计算 ref_diffs 时的 batch size（此时只有 lm_ref 在显存里，可以开大一点）",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=32,
        help="等效 batch size = batch_size * gradient_accumulation_steps（默认 2*32=64）",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--val_size",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--max_train_examples",
        type=int,
        default=None,
        help="可选限制训练样本条数（例如 12800 = 200 steps；默认 None 使用全部单轮 HH 数据）",
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--log_every",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--eval_every",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--keep_last_n_checkpoints",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="设为 'auto' 自动从 output_dir 下最新 step_* 续训，或传入具体 checkpoint 目录",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--use_wandb",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="cs336-alignment-dpo",
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="sdpa",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


if __name__ == "__main__":
    args = make_parser().parse_args()
    train(args)
