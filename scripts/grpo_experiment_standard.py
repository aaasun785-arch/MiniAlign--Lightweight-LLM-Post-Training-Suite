"""Standard on-policy GRPO training script for OLMo-2-0425-1B on GSM8K.

Implements Problem (grpo_experiments_standard_on_policy) from CS336 Assignment 5,
and supports both:
  1. Two-GPU vLLM server + NCCL weight sync (`--backend vllm_server`, default)
  2. Single-GPU Colab L4 mode (`--backend hf --gradient-checkpointing`) with
     SDPA fallback, optional 8-bit AdamW, and checkpoint resume.

Example (2-GPU vLLM server):
    uv run python -u scripts/grpo_experiment_standard.py \
        --num-rollout-steps 200 --seed 0

Example (Single-GPU Colab L4):
    python -u scripts/grpo_experiment_standard.py \
        --backend hf --policy-device cuda:0 --attn-implementation sdpa \
        --gradient-checkpointing --gradient-accumulation-steps 64 \
        --hf-gen-batch-size 32 --num-rollout-steps 50 --save-every 10 --resume
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.drgrpo_grader import (
    question_only_reward_fn,
    r1_zero_reward_fn,
)
from cs336_alignment.grpo import (
    get_response_log_probs,
    grpo_train_step,
    tokenize_prompt_and_output,
)
from cs336_alignment.vllm_utils import VLLMCompletion, VLLMServer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PromptSpec:
    name: str
    prompt_path: Path
    reward_fn: Callable[[str, str], dict[str, float]]
    stop_strings: list[str] | None


PROMPT_SPECS: dict[str, PromptSpec] = {
    "r1_zero": PromptSpec(
        name="r1_zero",
        prompt_path=REPO_ROOT / "cs336_alignment/prompts/r1_zero.prompt",
        reward_fn=r1_zero_reward_fn,
        stop_strings=["</answer>"],
    ),
    "r1_zero_three_shot": PromptSpec(
        name="r1_zero_three_shot",
        prompt_path=REPO_ROOT / "cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt",
        reward_fn=r1_zero_reward_fn,
        stop_strings=["</answer>"],
    ),
    "question_only": PromptSpec(
        name="question_only",
        prompt_path=REPO_ROOT / "cs336_alignment/prompts/question_only.prompt",
        reward_fn=question_only_reward_fn,
        stop_strings=None,
    ),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_policy_model_and_tokenizer(
    model_id_or_dir: str,
    device: str,
    attn_implementation: str = "auto",
):
    """Load policy model with graceful fallback to SDPA when flash_attn is unavailable."""
    if attn_implementation == "auto":
        try:
            return get_model_and_tokenizer(model_id_or_dir, device)
        except Exception as exc:
            logger.warning(
                "get_model_and_tokenizer (flash_attention_2) failed (%s); falling back to sdpa.",
                exc,
            )
            attn_implementation = "eager" if device == "cpu" else "sdpa"

    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_dir,
        device_map=device,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
    return model, tokenizer


def extract_gsm8k_ground_truth(answer_text: str) -> str:
    """Extract final numeric/symbolic answer from GSM8K '{rationale} #### {answer}'."""
    return answer_text.split("####")[-1].strip()


def load_gsm8k_examples(
    path: Path,
    prompt_template: str,
    limit: int | None = None,
) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            examples.append(
                {
                    "question": row["question"],
                    "prompt": prompt_template.format(question=row["question"]),
                    "ground_truth": extract_gsm8k_ground_truth(row["answer"]),
                }
            )
    if limit is not None:
        examples = examples[:limit]
    return examples


def make_sampling_params(
    temperature: float,
    max_tokens: int,
    n: int,
    seed: int,
    stop_strings: list[str] | None,
) -> dict:
    params: dict = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "n": n,
        "seed": seed,
    }
    if stop_strings is not None:
        params["stop"] = stop_strings
        params["include_stop_str_in_output"] = True
    return params


def _truncate_at_stop_strings(
    text: str,
    stop_strings: list[str] | None,
    include_stop: bool = True,
) -> tuple[str, bool]:
    if not stop_strings:
        return text, False
    earliest_idx: int | None = None
    earliest_stop: str = ""
    for stop in stop_strings:
        idx = text.find(stop)
        if idx != -1 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx
            earliest_stop = stop
    if earliest_idx is None:
        return text, False
    end = earliest_idx + len(earliest_stop) if include_stop else earliest_idx
    return text[:end], True


@torch.no_grad()
def generate_completions_hf(
    model: torch.nn.Module,
    tokenizer,
    prompts: list[str],
    sampling_params: dict,
    batch_size: int = 32,
    gradient_checkpointing: bool = False,
) -> list[VLLMCompletion]:
    """Single-GPU rollout generation using HuggingFace model.generate()."""
    device = next(model.parameters()).device
    n = int(sampling_params["n"])
    temperature = float(sampling_params["temperature"])
    max_tokens = int(sampling_params["max_tokens"])
    stop_strings = sampling_params.get("stop")
    include_stop = bool(sampling_params.get("include_stop_str_in_output", True))

    expanded_prompts = [p for p in prompts for _ in range(n)]

    was_training = model.training
    orig_padding_side = tokenizer.padding_side
    orig_pad_token_id = tokenizer.pad_token_id
    orig_use_cache = getattr(model.config, "use_cache", True)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model.eval()
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True

    completions: list[VLLMCompletion] = []
    try:
        for start in range(0, len(expanded_prompts), batch_size):
            batch_prompts = expanded_prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(device)
            input_len = enc["input_ids"].shape[1]

            gen_kwargs: dict = {
                "max_new_tokens": max_tokens,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "use_cache": True,
            }
            if temperature > 0.0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 1.0
            else:
                gen_kwargs["do_sample"] = False

            if stop_strings:
                gen_kwargs["stop_strings"] = stop_strings
                gen_kwargs["tokenizer"] = tokenizer

            outputs = model.generate(**enc, **gen_kwargs)
            gen_ids = outputs[:, input_len:]

            for row_ids in gen_ids:
                ids_list = row_ids.tolist()
                # Strip trailing pad tokens if any
                while ids_list and ids_list[-1] == tokenizer.pad_token_id and tokenizer.pad_token_id != tokenizer.eos_token_id:
                    ids_list.pop()
                raw_text = tokenizer.decode(ids_list, skip_special_tokens=True)
                text, hit_stop = _truncate_at_stop_strings(
                    raw_text, stop_strings, include_stop=include_stop
                )
                if hit_stop:
                    final_ids = tokenizer.encode(text, add_special_tokens=False)
                    finish_reason = "stop"
                else:
                    final_ids = ids_list
                    finish_reason = "length" if len(ids_list) >= max_tokens else "stop"
                completions.append(
                    VLLMCompletion(
                        text=text,
                        token_ids=final_ids,
                        finish_reason=finish_reason,
                    )
                )
    finally:
        tokenizer.padding_side = orig_padding_side
        tokenizer.pad_token_id = orig_pad_token_id
        model.config.use_cache = orig_use_cache
        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
        if was_training:
            model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return completions


def generate_completions_dispatch(
    backend: str,
    vllm_server: VLLMServer | None,
    model: torch.nn.Module,
    tokenizer,
    prompts: list[str],
    sampling_params: dict,
    vllm_batch_size: int | None,
    hf_gen_batch_size: int,
    gradient_checkpointing: bool,
) -> list[VLLMCompletion]:
    if backend == "vllm_server":
        assert vllm_server is not None
        return vllm_server.generate_completions(
            prompts=prompts,
            sampling_params=sampling_params,
            batch_size=vllm_batch_size,
        )
    return generate_completions_hf(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        sampling_params=sampling_params,
        batch_size=hf_gen_batch_size,
        gradient_checkpointing=gradient_checkpointing,
    )


def completion_token_length(completion: VLLMCompletion, tokenizer) -> int:
    if completion.token_ids:
        return len(completion.token_ids)
    return len(tokenizer.encode(completion.text, add_special_tokens=False))


def compute_pass_at_k(
    rewards: list[float],
    group_size: int,
    k: int,
) -> float:
    n_groups = len(rewards) // group_size
    if n_groups == 0:
        return 0.0
    hits = 0
    for i in range(n_groups):
        group = rewards[i * group_size : (i + 1) * group_size]
        if any(r > 0.0 for r in group[:k]):
            hits += 1
    return hits / n_groups


@torch.no_grad()
def compute_old_log_probs_batched(
    model: torch.nn.Module,
    tokenizer,
    repeated_prompts: list[str],
    rollout_responses: list[str],
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute per-token log-probs under the sampling policy for off-policy updates."""
    tokenized = tokenize_prompt_and_output(
        prompt_strs=repeated_prompts,
        output_strs=rollout_responses,
        tokenizer=tokenizer,
    )
    input_ids_all = tokenized["input_ids"]
    labels_all = tokenized["labels"]
    was_training = model.training
    model.eval()
    chunks: list[torch.Tensor] = []
    for start in range(0, input_ids_all.size(0), batch_size):
        mb_input_ids = input_ids_all[start : start + batch_size].to(device)
        mb_labels = labels_all[start : start + batch_size].to(device)
        out = get_response_log_probs(
            model=model,
            input_ids=mb_input_ids,
            labels=mb_labels,
            return_token_entropy=False,
        )
        chunks.append(out["log_probs"].detach().cpu())
    if was_training:
        model.train()
    return torch.cat(chunks, dim=0)


def evaluate_validation(
    backend: str,
    vllm_server: VLLMServer | None,
    model: torch.nn.Module,
    val_examples: list[dict[str, str]],
    spec: PromptSpec,
    tokenizer,
    temperature: float,
    max_tokens: int,
    seed: int,
    vllm_batch_size: int | None,
    hf_gen_batch_size: int,
    gradient_checkpointing: bool,
) -> tuple[dict[str, float], list[dict]]:
    prompts = [ex["prompt"] for ex in val_examples]
    sampling_params = make_sampling_params(
        temperature=temperature,
        max_tokens=max_tokens,
        n=1,
        seed=seed,
        stop_strings=spec.stop_strings,
    )
    completions = generate_completions_dispatch(
        backend=backend,
        vllm_server=vllm_server,
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        sampling_params=sampling_params,
        vllm_batch_size=vllm_batch_size,
        hf_gen_batch_size=hf_gen_batch_size,
        gradient_checkpointing=gradient_checkpointing,
    )

    total_rewards: list[float] = []
    format_rewards: list[float] = []
    answer_rewards: list[float] = []
    response_lengths: list[int] = []
    records: list[dict] = []

    for ex, comp in zip(val_examples, completions):
        scores = spec.reward_fn(comp.text, ex["ground_truth"])
        resp_len = completion_token_length(comp, tokenizer)
        total_rewards.append(scores["reward"])
        format_rewards.append(scores["format_reward"])
        answer_rewards.append(scores["answer_reward"])
        response_lengths.append(resp_len)
        records.append(
            {
                "question": ex["question"],
                "prompt": ex["prompt"],
                "ground_truth": ex["ground_truth"],
                "response": comp.text,
                "finish_reason": comp.finish_reason,
                "response_length": resp_len,
                **scores,
            }
        )

    n = max(len(records), 1)
    metrics = {
        "val/reward": sum(total_rewards) / n,
        "val/format_reward": sum(format_rewards) / n,
        "val/answer_reward": sum(answer_rewards) / n,
        "val/avg_response_length": sum(response_lengths) / n,
    }
    return metrics, records


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.exists():
        return None
    ckpts: list[tuple[int, Path]] = []
    for p in output_dir.iterdir():
        if (
            p.is_dir()
            and p.name.startswith("checkpoint_step_")
            and (p / "training_state.pt").exists()
        ):
            try:
                step = int(p.name.removeprefix("checkpoint_step_"))
                ckpts.append((step, p))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def cleanup_old_checkpoints(output_dir: Path, keep_last_n: int) -> None:
    if keep_last_n <= 0 or not output_dir.exists():
        return
    ckpts: list[tuple[int, Path]] = []
    for p in output_dir.iterdir():
        if (
            p.is_dir()
            and p.name.startswith("checkpoint_step_")
            and (p / "training_state.pt").exists()
        ):
            try:
                step = int(p.name.removeprefix("checkpoint_step_"))
                ckpts.append((step, p))
            except ValueError:
                continue
    ckpts.sort(key=lambda x: x[0])
    for _, old_dir in ckpts[:-keep_last_n]:
        shutil.rmtree(old_dir, ignore_errors=True)


def save_checkpoint(
    output_dir: Path,
    step: int,
    model: torch.nn.Module,
    tokenizer,
    optimizer: torch.optim.Optimizer,
    rng: random.Random,
    keep_last_n: int = 2,
) -> Path:
    ckpt_dir = output_dir / f"checkpoint_step_{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    state = {
        "step": step,
        "optimizer": optimizer.state_dict(),
        "pool_rng_state": rng.getstate(),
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
    cleanup_old_checkpoints(output_dir, keep_last_n)
    logger.info("Saved checkpoint at step %d -> %s", step, ckpt_dir)
    return ckpt_dir


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run standard on-policy GRPO (and variants) on GSM8K."
    )
    # Model, prompt, data
    parser.add_argument("--model-id", type=str, default="allenai/OLMo-2-0425-1B")
    parser.add_argument(
        "--prompt-name",
        type=str,
        default="r1_zero",
        choices=list(PROMPT_SPECS.keys()),
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=REPO_ROOT / "data/gsm8k/train.jsonl",
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=REPO_ROOT / "data/gsm8k/test.jsonl",
    )
    parser.add_argument("--n-train-examples", type=int, default=6400)
    parser.add_argument("--n-val-examples", type=int, default=1024)

    # Suggested default hyperparameters for standard on-policy GRPO
    parser.add_argument("--num-rollout-steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--rollout-batch-size", type=int, default=256)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=32)
    parser.add_argument("--sampling-temperature", type=float, default=1.0)
    parser.add_argument("--sampling-max-tokens", type=int, default=512)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)

    # Algorithm options (defaults = standard on-policy GRPO)
    parser.add_argument("--baseline", type=str, default="mean", choices=["mean", "none"])
    parser.add_argument("--advantage-eps", type=float, default=1e-6)
    parser.add_argument(
        "--advantage-normalizer",
        type=str,
        default="std",
        choices=["std", "none", "mean"],
    )
    parser.add_argument(
        "--importance-reweighting-method",
        type=str,
        default="none",
        choices=["none", "noclip", "grpo", "gspo"],
    )
    parser.add_argument("--cliprange", type=float, default=None)
    parser.add_argument(
        "--loss-normalization",
        type=str,
        default="sequence",
        choices=["sequence", "constant"],
    )
    parser.add_argument("--normalization-constant", type=int, default=None)

    # Eval, logging, checkpoints
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--log-rollouts-every", type=int, default=40)
    parser.add_argument("--num-logged-rollouts", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--keep-last-n-checkpoints", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-final-model", action="store_true")

    # Hardware / Backend / Memory (supports 2-GPU vLLM or 1-GPU Colab L4)
    parser.add_argument(
        "--backend",
        type=str,
        default="vllm_server",
        choices=["vllm_server", "hf"],
        help="'vllm_server' for 2-GPU NCCL setup; 'hf' for single-GPU Colab L4.",
    )
    parser.add_argument("--policy-device", type=str, default="cuda:0")
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default="auto",
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument(
        "--use-8bit-adam",
        action="store_true",
        help="Use bitsandbytes AdamW8bit to save ~9GB VRAM on 24GB GPUs like Colab L4.",
    )
    parser.add_argument("--hf-gen-batch-size", type=int, default=32)
    parser.add_argument("--vllm-gpu", type=int, default=1)
    parser.add_argument("--vllm-port", type=int, default=8000)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--vllm-batch-size", type=int, default=None)
    parser.add_argument("--vllm-logging-level", type=str, default="ERROR")

    # Wandb
    parser.add_argument("--wandb-project", type=str, default="cs336-a5-grpo")
    parser.add_argument("--wandb-group", type=str, default="grpo_standard")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    return parser


def main() -> None:
    args = make_parser().parse_args()

    if args.rollout_batch_size % args.group_size != 0:
        raise ValueError(
            f"rollout_batch_size ({args.rollout_batch_size}) must be divisible by group_size ({args.group_size})."
        )
    if args.rollout_batch_size % args.train_batch_size != 0:
        raise ValueError(
            f"rollout_batch_size ({args.rollout_batch_size}) must be divisible by train_batch_size ({args.train_batch_size})."
        )
    if args.train_batch_size % args.group_size != 0:
        raise ValueError(
            f"train_batch_size ({args.train_batch_size}) must be divisible by group_size ({args.group_size})."
        )
    if args.loss_normalization == "constant" and args.normalization_constant is None:
        args.normalization_constant = args.train_batch_size * args.sampling_max_tokens

    set_seed(args.seed)

    spec = PROMPT_SPECS[args.prompt_name]
    prompt_template = spec.prompt_path.read_text(encoding="utf-8")

    output_dir = args.output_dir or (
        REPO_ROOT
        / "outputs"
        / args.wandb_group
        / f"{args.prompt_name}_lr{args.learning_rate}_seed{args.seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = output_dir / "metrics.jsonl"

    # Check for resume checkpoint
    resume_ckpt: Path | None = None
    if args.resume:
        resume_ckpt = find_latest_checkpoint(output_dir)
        if resume_ckpt is not None:
            logger.info("Resuming from checkpoint: %s", resume_ckpt)
        else:
            logger.info("--resume passed, but no checkpoint found in %s; starting fresh.", output_dir)

    # Save run config
    (output_dir / "config.json").write_text(
        json.dumps(
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            indent=2,
        ),
        encoding="utf-8",
    )

    # 1. Load datasets
    train_examples = load_gsm8k_examples(
        args.train_path, prompt_template, limit=args.n_train_examples
    )
    val_examples = load_gsm8k_examples(
        args.val_path, prompt_template, limit=args.n_val_examples
    )
    logger.info(
        "Loaded %d train examples and %d val examples (prompt=%s, backend=%s).",
        len(train_examples),
        len(val_examples),
        spec.name,
        args.backend,
    )

    # 2. Initialize Wandb (optional)
    wandb_run = None
    if not args.no_wandb:
        import wandb

        run_name = (
            args.wandb_run_name
            or f"{args.wandb_group}_{args.prompt_name}_lr{args.learning_rate}_seed{args.seed}"
        )
        wandb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name=run_name,
            config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            resume="allow" if args.resume else None,
        )

    # 3. Start vLLM server only when using vllm_server backend
    vllm_server: VLLMServer | None = None
    model_load_source = str(resume_ckpt) if resume_ckpt is not None else args.model_id
    if args.backend == "vllm_server":
        vllm_server = VLLMServer(
            model_id=model_load_source,
            port=args.vllm_port,
            gpu=args.vllm_gpu,
            seed=args.seed,
            logging_level=args.vllm_logging_level,
            gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        )

    try:
        if vllm_server is not None:
            vllm_server.start()

        # 4. Load policy model, tokenizer, and optimizer on training GPU
        logger.info(
            "Loading policy model %s onto %s (attn=%s)...",
            model_load_source,
            args.policy_device,
            args.attn_implementation,
        )
        model, tokenizer = load_policy_model_and_tokenizer(
            model_load_source,
            args.policy_device,
            attn_implementation=args.attn_implementation,
        )
        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
            logger.info("Enabled gradient checkpointing (use_cache=False).")
        model.train()
        policy_device = next(model.parameters()).device

        if args.use_8bit_adam:
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(
                model.parameters(),
                lr=args.learning_rate,
                betas=(0.9, 0.95),
                weight_decay=0.0,
            )
            logger.info("Using bitsandbytes AdamW8bit optimizer.")
        else:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.learning_rate,
                betas=(0.9, 0.95),
                weight_decay=0.0,
            )

        rng = random.Random(args.seed)
        start_step = 0
        if resume_ckpt is not None:
            state = torch.load(
                resume_ckpt / "training_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            optimizer.load_state_dict(state["optimizer"])
            start_step = int(state["step"])
            if "pool_rng_state" in state:
                rng.setstate(state["pool_rng_state"])
            if "py_rng_state" in state:
                random.setstate(state["py_rng_state"])
            if "torch_rng_state" in state:
                torch.set_rng_state(state["torch_rng_state"])
            if state.get("cuda_rng_state") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(state["cuda_rng_state"])
            logger.info("Restored optimizer & RNG state from step %d.", start_step)

        # 5. Initialize NCCL weight sync if using vLLM server
        if vllm_server is not None:
            vllm_server.init_weight_sync(args.policy_device)
            vllm_server.sync_policy_weights(model)

        # Evaluate step 0 only on a fresh run
        if start_step == 0 and args.eval_every > 0:
            val_t0 = time.monotonic()
            val_metrics, val_records = evaluate_validation(
                backend=args.backend,
                vllm_server=vllm_server,
                model=model,
                val_examples=val_examples,
                spec=spec,
                tokenizer=tokenizer,
                temperature=args.sampling_temperature,
                max_tokens=args.sampling_max_tokens,
                seed=args.seed,
                vllm_batch_size=args.vllm_batch_size,
                hf_gen_batch_size=args.hf_gen_batch_size,
                gradient_checkpointing=args.gradient_checkpointing,
            )
            val_metrics["step"] = 0
            val_metrics["val/eval_time_s"] = time.monotonic() - val_t0
            logger.info(
                "[Step 0] val/reward=%.4f val/format_reward=%.4f val/avg_len=%.1f (%.1fs)",
                val_metrics["val/reward"],
                val_metrics["val/format_reward"],
                val_metrics["val/avg_response_length"],
                val_metrics["val/eval_time_s"],
            )
            append_jsonl(metrics_jsonl, val_metrics)
            save_jsonl(
                output_dir / "val_rollouts_step_0.jsonl",
                val_records[: args.num_logged_rollouts],
            )
            if wandb_run is not None:
                wandb_run.log(val_metrics, step=0)

        # 6. GRPO training loop
        n_prompts_per_rollout = args.rollout_batch_size // args.group_size
        n_minibatches = args.rollout_batch_size // args.train_batch_size
        train_pool: list[dict[str, str]] = []

        for step in range(start_step + 1, args.num_rollout_steps + 1):
            step_t0 = time.monotonic()

            # Sample B prompts (cycling through shuffled epochs)
            batch_examples: list[dict[str, str]] = []
            while len(batch_examples) < n_prompts_per_rollout:
                if not train_pool:
                    train_pool = list(train_examples)
                    rng.shuffle(train_pool)
                needed = n_prompts_per_rollout - len(batch_examples)
                batch_examples.extend(train_pool[:needed])
                train_pool = train_pool[needed:]

            batch_prompts = [ex["prompt"] for ex in batch_examples]

            # Sync latest weights (vLLM) and generate G rollouts per prompt
            if vllm_server is not None:
                vllm_server.sync_policy_weights(model)
            rollout_t0 = time.monotonic()
            sampling_params = make_sampling_params(
                temperature=args.sampling_temperature,
                max_tokens=args.sampling_max_tokens,
                n=args.group_size,
                seed=args.seed + step,
                stop_strings=spec.stop_strings,
            )
            completions = generate_completions_dispatch(
                backend=args.backend,
                vllm_server=vllm_server,
                model=model,
                tokenizer=tokenizer,
                prompts=batch_prompts,
                sampling_params=sampling_params,
                vllm_batch_size=args.vllm_batch_size,
                hf_gen_batch_size=args.hf_gen_batch_size,
                gradient_checkpointing=args.gradient_checkpointing,
            )
            rollout_time = time.monotonic() - rollout_t0

            repeated_prompts = [
                ex["prompt"] for ex in batch_examples for _ in range(args.group_size)
            ]
            repeated_ground_truths = [
                ex["ground_truth"] for ex in batch_examples for _ in range(args.group_size)
            ]
            rollout_responses = [c.text for c in completions]
            rollout_lengths = [completion_token_length(c, tokenizer) for c in completions]

            # Compute old_log_probs only when needed for off-policy reweighting
            old_log_probs_all: torch.Tensor | None = None
            if args.importance_reweighting_method != "none":
                mb_for_old = max(
                    1, args.train_batch_size // max(1, args.gradient_accumulation_steps)
                )
                old_log_probs_all = compute_old_log_probs_batched(
                    model=model,
                    tokenizer=tokenizer,
                    repeated_prompts=repeated_prompts,
                    rollout_responses=rollout_responses,
                    batch_size=mb_for_old,
                    device=policy_device,
                )

            # Take 1 step (on-policy) or n_minibatches steps (off-policy)
            train_t0 = time.monotonic()
            mb_losses: list[float] = []
            mb_grad_norms: list[float] = []
            mb_entropies: list[float] = []
            mb_clip_fracs: list[float] = []
            mb_active_fracs: list[float] = []
            mb_rewards: list[float] = []
            mb_format_rewards: list[float] = []
            mb_answer_rewards: list[float] = []

            for mb_idx in range(n_minibatches):
                s = mb_idx * args.train_batch_size
                e = s + args.train_batch_size
                mb_old_lp = (
                    old_log_probs_all[s:e] if old_log_probs_all is not None else None
                )
                loss, meta = grpo_train_step(
                    model=model,
                    tokenizer=tokenizer,
                    optimizer=optimizer,
                    gradient_accumulation_steps=args.gradient_accumulation_steps,
                    max_grad_norm=args.max_grad_norm,
                    reward_fn=spec.reward_fn,
                    repeated_prompts=repeated_prompts[s:e],
                    rollout_responses=rollout_responses[s:e],
                    repeated_ground_truths=repeated_ground_truths[s:e],
                    group_size=args.group_size,
                    baseline=args.baseline,
                    advantage_eps=args.advantage_eps,
                    advantage_normalizer=args.advantage_normalizer,
                    importance_reweighting_method=args.importance_reweighting_method,
                    old_log_probs=mb_old_lp,
                    cliprange=args.cliprange,
                    loss_normalization=args.loss_normalization,
                    normalization_constant=args.normalization_constant,
                )
                mb_losses.append(loss.item())
                mb_grad_norms.append(float(meta["grad_norm"]))
                mb_entropies.append(float(meta["token_entropy"]))
                mb_clip_fracs.append(float(meta.get("clip_fraction", 0.0)))
                mb_active_fracs.append(float(meta.get("active_fraction", 0.0)))
                mb_rewards.append(float(meta["mean_reward"]))
                mb_format_rewards.append(float(meta["mean_format_reward"]))
                mb_answer_rewards.append(float(meta["mean_answer_reward"]))

            train_time = time.monotonic() - train_t0

            # Compute pass@1 and pass@G on the rollout batch for diagnostics
            rollout_scores = [
                spec.reward_fn(resp, gt)
                for resp, gt in zip(rollout_responses, repeated_ground_truths)
            ]
            rollout_raw_rewards = [s["reward"] for s in rollout_scores]

            log_dict: dict[str, float | int] = {
                "step": step,
                "train/loss": sum(mb_losses) / len(mb_losses),
                "train/grad_norm": sum(mb_grad_norms) / len(mb_grad_norms),
                "train/token_entropy": sum(mb_entropies) / len(mb_entropies),
                "train/reward": sum(mb_rewards) / len(mb_rewards),
                "train/format_reward": sum(mb_format_rewards) / len(mb_format_rewards),
                "train/answer_reward": sum(mb_answer_rewards) / len(mb_answer_rewards),
                "train/avg_response_length": sum(rollout_lengths) / max(len(rollout_lengths), 1),
                "train/pass_at_1": compute_pass_at_k(rollout_raw_rewards, args.group_size, 1),
                f"train/pass_at_{args.group_size}": compute_pass_at_k(
                    rollout_raw_rewards, args.group_size, args.group_size
                ),
                "train/clip_fraction": sum(mb_clip_fracs) / len(mb_clip_fracs),
                "train/active_fraction": sum(mb_active_fracs) / len(mb_active_fracs),
                "time/rollout_s": rollout_time,
                "time/train_s": train_time,
                "time/step_s": time.monotonic() - step_t0,
            }

            # Periodically log qualitative training rollouts
            if args.log_rollouts_every > 0 and (
                step % args.log_rollouts_every == 0 or step == 1 or step == args.num_rollout_steps
            ):
                rollout_rows = [
                    {
                        "step": step,
                        "prompt": repeated_prompts[i],
                        "ground_truth": repeated_ground_truths[i],
                        "response": rollout_responses[i],
                        "response_length": rollout_lengths[i],
                        **rollout_scores[i],
                    }
                    for i in range(min(args.num_logged_rollouts, len(rollout_responses)))
                ]
                save_jsonl(output_dir / f"train_rollouts_step_{step}.jsonl", rollout_rows)
                if wandb_run is not None:
                    import wandb

                    table = wandb.Table(
                        columns=[
                            "step",
                            "prompt",
                            "ground_truth",
                            "response",
                            "reward",
                            "format_reward",
                            "response_length",
                        ],
                        data=[
                            [
                                r["step"],
                                r["prompt"],
                                r["ground_truth"],
                                r["response"],
                                r["reward"],
                                r["format_reward"],
                                r["response_length"],
                            ]
                            for r in rollout_rows[:16]
                        ],
                    )
                    wandb_run.log({"train/rollouts": table}, step=step)

            # Periodically evaluate on validation set
            if args.eval_every > 0 and (
                step % args.eval_every == 0 or step == args.num_rollout_steps
            ):
                if vllm_server is not None:
                    vllm_server.sync_policy_weights(model)
                val_t0 = time.monotonic()
                val_metrics, val_records = evaluate_validation(
                    backend=args.backend,
                    vllm_server=vllm_server,
                    model=model,
                    val_examples=val_examples,
                    spec=spec,
                    tokenizer=tokenizer,
                    temperature=args.sampling_temperature,
                    max_tokens=args.sampling_max_tokens,
                    seed=args.seed + 10000 + step,
                    vllm_batch_size=args.vllm_batch_size,
                    hf_gen_batch_size=args.hf_gen_batch_size,
                    gradient_checkpointing=args.gradient_checkpointing,
                )
                val_metrics["val/eval_time_s"] = time.monotonic() - val_t0
                log_dict.update(val_metrics)
                save_jsonl(
                    output_dir / f"val_rollouts_step_{step}.jsonl",
                    val_records[: args.num_logged_rollouts],
                )
                logger.info(
                    "[Step %d/%d] train/loss=%.4f train/reward=%.4f train/fmt=%.4f "
                    "train/ent=%.4f grad=%.3f | val/reward=%.4f val/fmt=%.4f val/len=%.1f",
                    step,
                    args.num_rollout_steps,
                    log_dict["train/loss"],
                    log_dict["train/reward"],
                    log_dict["train/format_reward"],
                    log_dict["train/token_entropy"],
                    log_dict["train/grad_norm"],
                    val_metrics["val/reward"],
                    val_metrics["val/format_reward"],
                    val_metrics["val/avg_response_length"],
                )
            else:
                logger.info(
                    "[Step %d/%d] train/loss=%.4f train/reward=%.4f train/fmt=%.4f "
                    "train/ent=%.4f grad=%.3f active=%.2f (%.1fs)",
                    step,
                    args.num_rollout_steps,
                    log_dict["train/loss"],
                    log_dict["train/reward"],
                    log_dict["train/format_reward"],
                    log_dict["train/token_entropy"],
                    log_dict["train/grad_norm"],
                    log_dict["train/active_fraction"],
                    log_dict["time/step_s"],
                )

            append_jsonl(metrics_jsonl, log_dict)
            if wandb_run is not None:
                wandb_run.log(log_dict, step=step)

            # Periodic checkpoint for Colab disconnect resilience
            if args.save_every > 0 and (
                step % args.save_every == 0 or step == args.num_rollout_steps
            ):
                save_checkpoint(
                    output_dir=output_dir,
                    step=step,
                    model=model,
                    tokenizer=tokenizer,
                    optimizer=optimizer,
                    rng=rng,
                    keep_last_n=args.keep_last_n_checkpoints,
                )

        if args.save_final_model:
            final_dir = output_dir / "final_model"
            logger.info("Saving final model to %s...", final_dir)
            model.save_pretrained(save_directory=final_dir)
            tokenizer.save_pretrained(save_directory=final_dir)

    finally:
        if vllm_server is not None:
            vllm_server.stop()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
