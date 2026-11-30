import argparse
import math
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from cs336_alignment.SFT import SFT_dataset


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
    scheduler,
    optimizer_step: int,
    batch_idx: int,
    wandb_run_id: str | None,
):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    state = {
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "optimizer_step": optimizer_step,
        "batch_idx": batch_idx,
        "wandb_run_id": wandb_run_id,
        "py_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }
    # 先写临时文件再原子替换，防止保存中途断连导致 checkpoint 损坏
    tmp_path = ckpt_dir / "training_state.pt.tmp"
    final_path = ckpt_dir / "training_state.pt"
    torch.save(state, tmp_path)
    tmp_path.replace(final_path)


def evaluate(model, dataloader, device):
    model.eval()

    total_loss = 0.0
    num_batches = 0

    with torch.inference_mode():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids).logits

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
            )

            total_loss += loss.item()
            num_batches += 1

    model.train()

    return total_loss / num_batches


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

    # 固定随机种子，保证断点续训时数据顺序一致
    set_seed(args.seed)

    load_path = str(resume_dir) if resume_dir is not None else args.model_path

    # 1. tokenizer
    tokenizer = AutoTokenizer.from_pretrained(load_path)

    # 2. datasets
    train_dataset = SFT_dataset(
        tokenizer=tokenizer,
        dataset_path=args.train_path,
        seq_length=args.seq_length,
        shuffle=True,
    )

    val_dataset = SFT_dataset(
        tokenizer=tokenizer,
        dataset_path=args.val_path,
        seq_length=args.seq_length,
        shuffle=False,
    )

    # 3. dataloaders（使用固定 seed 的 generator，续训跳过已跑 batch 时顺序完全一致）
    dl_generator = torch.Generator()
    dl_generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=dl_generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    # 4. model
    model = AutoModelForCausalLM.from_pretrained(
        load_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
    ).to(device)

    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    model.train()

    # 5. optimizer & scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # 一个 optimizer step 包含多个 microbatch
    num_batches = len(train_loader)
    num_update_steps = math.ceil(
        num_batches
        / args.gradient_accumulation_steps
    )
    effective_batch_size = args.batch_size * args.gradient_accumulation_steps
    print(
        f"Loaded SFT dataset: train_batches={num_batches}, val_batches={len(val_loader)} | "
        f"batch_size={args.batch_size} x grad_accum={args.gradient_accumulation_steps} "
        f"(effective_bs={effective_batch_size}), total_steps={num_update_steps}"
    )

    warmup_steps = int(
        args.warmup_ratio * num_update_steps
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_update_steps,
    )

    optimizer.zero_grad()

    optimizer_step = 0
    last_batch_idx = -1
    wandb_run_id: str | None = None

    if resume_dir is not None:
        state = torch.load(
            resume_dir / "training_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        optimizer_step = state["optimizer_step"]
        last_batch_idx = state["batch_idx"]
        wandb_run_id = state.get("wandb_run_id")
        if state.get("py_rng_state") is not None:
            random.setstate(state["py_rng_state"])
        if state.get("torch_rng_state") is not None:
            torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        print(
            f"Restored state: optimizer_step={optimizer_step}, "
            f"skipping batches <= {last_batch_idx}"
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

    accum_loss = 0.0
    accum_count = 0
    step_start_time = time.perf_counter()

    # 7. 一个 epoch（每次迭代处理一个 microbatch）
    for batch_idx, batch in enumerate(train_loader):
        if batch_idx <= last_batch_idx:
            continue

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        # 当前 accumulation window 实际包含的 microbatch 数（处理末尾余数）
        window_start_batch = (
            batch_idx // args.gradient_accumulation_steps
        ) * args.gradient_accumulation_steps
        window_end_batch = min(
            window_start_batch + args.gradient_accumulation_steps,
            num_batches,
        )
        window_num_batches = window_end_batch - window_start_batch

        # forward
        logits = model(input_ids).logits

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),  # [B,T,V]->[B*T,V]
            labels.reshape(-1),
        )

        # gradient accumulation
        (loss / window_num_batches).backward()
        accum_loss += loss.item()
        accum_count += 1

        is_step_boundary = (
            (batch_idx + 1) % args.gradient_accumulation_steps == 0
            or (batch_idx + 1) == num_batches
        )

        if is_step_boundary and accum_count > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                args.max_grad_norm,
            )

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            optimizer_step += 1

            step_loss = accum_loss / accum_count
            grad_norm_val = (
                grad_norm.item()
                if isinstance(grad_norm, torch.Tensor)
                else float(grad_norm)
            )
            step_sec = time.perf_counter() - step_start_time
            step_start_time = time.perf_counter()

            accum_loss = 0.0
            accum_count = 0

            if optimizer_step % args.log_every == 0:
                current_lr = scheduler.get_last_lr()[0]
                print(
                    f"step={optimizer_step}/{num_update_steps} "
                    f"train_loss={step_loss:.4f} "
                    f"grad_norm={grad_norm_val:.4f} "
                    f"lr={current_lr:.2e} "
                    f"({step_sec:.1f}s/step)"
                )
                if args.use_wandb:
                    wandb.log(
                        {
                            "train/loss": step_loss,
                            "train/lr": current_lr,
                            "train/grad_norm": grad_norm_val,
                        },
                        step=optimizer_step,
                    )

            if optimizer_step % args.eval_every == 0:
                val_loss = evaluate(
                    model,
                    val_loader,
                    device,
                )

                print(
                    f"step={optimizer_step} "
                    f"val_loss={val_loss:.4f}"
                )
                if args.use_wandb:
                    wandb.log(
                        {"val/loss": val_loss},
                        step=optimizer_step,
                    )

            if args.save_every > 0 and optimizer_step % args.save_every == 0:
                ckpt_dir = output_dir / f"step_{optimizer_step}"
                save_checkpoint(
                    ckpt_dir=ckpt_dir,
                    model=model,
                    tokenizer=tokenizer,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    optimizer_step=optimizer_step,
                    batch_idx=batch_idx,
                    wandb_run_id=wandb_run_id,
                )
                cleanup_old_checkpoints(
                    output_dir, args.keep_last_n_checkpoints
                )
                print(f"Saved checkpoint to {ckpt_dir}")

    # 8. final validation
    val_loss = evaluate(
        model,
        val_loader,
        device,
    )

    print(f"final_val_loss={val_loss:.4f}")
    if args.use_wandb:
        wandb.log({"val/loss": val_loss}, step=optimizer_step)

    # 9. save final model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"Saved model to {output_dir}")

    if args.use_wandb:
        wandb.finish()


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--train_path",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--val_path",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--seq_length",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="训练 microbatch 的样本数",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=16,
        help="等效 batch size = batch_size * gradient_accumulation_steps（默认 2*16=32）",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.03,
    )
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--log_every",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--eval_every",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=100,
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
        help="设为 'auto' 自动从 output_dir 下最新 step_* 续训，或传入具体 checkpoint 目录路径",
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
        default="cs336-alignment-sft",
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