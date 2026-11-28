"""Evaluate OLMo-2-0425-1B prompting baselines on GSM8K (Problem: prompting_baselines).

Evaluates three prompting strategies on data/gsm8k/test.jsonl:
  1. question_only         (zero-shot, graded with question_only_reward_fn, no stop string)
  2. r1_zero               (zero-shot, graded with r1_zero_reward_fn, stop=["</answer>"])
  3. r1_zero_three_shot    (3-shot,    graded with r1_zero_reward_fn, stop=["</answer>"])

Designed to work cleanly on Google Colab with a model stored in Google Drive
(e.g. --model-path /content/drive/MyDrive/models/OLMo-2-0425-1B) as well as on
other GPU environments. Supports three inference backends:
  - vllm:        In-process vLLM (`vllm.LLM`), fastest and easiest on Colab GPUs.
  - vllm_server: Uses `cs336_alignment.vllm_utils.VLLMServer`.
  - hf:          HuggingFace `transformers` fallback (no vLLM required).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from cs336_alignment.drgrpo_grader import (
    question_only_reward_fn,
    r1_zero_reward_fn,
)

DEFAULT_MODEL_PATH = "allenai/OLMo-2-0425-1B"
DEFAULT_DATASET_PATH = Path("data/gsm8k/test.jsonl")
DEFAULT_OUTPUT_DIR = Path("outputs/prompting_baselines")


@dataclass(frozen=True)
class PromptSpec:
    name: str
    prompt_path: Path
    reward_fn: Callable[[str, str], dict[str, float]]
    stop_strings: list[str] | None


PROMPT_SPECS: dict[str, PromptSpec] = {
    "question_only": PromptSpec(
        name="question_only",
        prompt_path=Path("cs336_alignment/prompts/question_only.prompt"),
        reward_fn=question_only_reward_fn,
        stop_strings=None,
    ),
    "r1_zero": PromptSpec(
        name="r1_zero",
        prompt_path=Path("cs336_alignment/prompts/r1_zero.prompt"),
        reward_fn=r1_zero_reward_fn,
        stop_strings=["</answer>"],
    ),
    "r1_zero_three_shot": PromptSpec(
        name="r1_zero_three_shot",
        prompt_path=Path("cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt"),
        reward_fn=r1_zero_reward_fn,
        stop_strings=["</answer>"],
    ),
}


def resolve_model_path(model_path: str) -> tuple[str, bool]:
    """Validate local/Google Drive model paths and detect whether local_files_only applies."""
    expanded = Path(model_path).expanduser()
    looks_local = (
        model_path.startswith(("/", "./", "../", "~"))
        or expanded.exists()
    )
    if looks_local:
        if not expanded.exists():
            raise FileNotFoundError(
                f"Local model path does not exist: {expanded}\n"
                "If running on Google Colab, make sure Google Drive is mounted "
                "(drive.mount('/content/drive')) and the model directory path is correct."
            )
        return str(expanded.resolve()), True
    return model_path, False


def extract_gsm8k_ground_truth(answer_text: str) -> str:
    """Extract the final ground-truth answer from GSM8K '{rationale} #### {answer}'."""
    return answer_text.split("####")[-1].strip()


def load_gsm8k_dataset(path: Path, limit: int | None = None) -> list[dict]:
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            examples.append(
                {
                    "question": row["question"],
                    "answer": row["answer"],
                    "ground_truth": extract_gsm8k_ground_truth(row["answer"]),
                }
            )
    if limit is not None:
        examples = examples[:limit]
    return examples


def format_prompts(examples: list[dict], prompt_path: Path) -> list[str]:
    template = prompt_path.read_text(encoding="utf-8")
    return [template.format(question=ex["question"]) for ex in examples]


def categorize_reward(scores: dict[str, float]) -> int:
    """Categorize a graded generation into categories 1, 2, or 3.

    1: format_reward == 1 and answer_reward == 1
    2: format_reward == 1 and answer_reward == 0
    3: format_reward == 0 and answer_reward == 0
    """
    fmt = scores["format_reward"]
    ans = scores["answer_reward"]
    if fmt == 1.0 and ans == 1.0:
        return 1
    if fmt == 1.0 and ans == 0.0:
        return 2
    if fmt == 0.0 and ans == 0.0:
        return 3
    raise ValueError(f"Unexpected reward combination: {scores}")


def generate_with_vllm_offline(
    llm,
    prompts: list[str],
    spec: PromptSpec,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
) -> list[str]:
    from vllm import SamplingParams

    sp_kwargs: dict = {
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "n": 1,
        "seed": seed,
    }
    if spec.stop_strings is not None:
        sp_kwargs["stop"] = spec.stop_strings
        sp_kwargs["include_stop_str_in_output"] = True

    sampling_params = SamplingParams(**sp_kwargs)
    outputs = llm.generate(prompts, sampling_params)
    return [out.outputs[0].text for out in outputs]


def generate_with_vllm_server(
    server,
    prompts: list[str],
    spec: PromptSpec,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    batch_size: int | None,
) -> list[str]:
    sampling_params: dict = {
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "n": 1,
        "seed": seed,
    }
    if spec.stop_strings is not None:
        sampling_params["stop"] = spec.stop_strings
        sampling_params["include_stop_str_in_output"] = True

    completions = server.generate_completions(
        prompts=prompts,
        sampling_params=sampling_params,
        batch_size=batch_size,
    )
    return [c.text for c in completions]


class FastStopStringsCriteria:
    """Lightweight stopping criteria that avoids HF StopStringCriteria's full-vocab scan."""

    def __init__(self, tokenizer, stop_strings: list[str], prompt_len: int, check_every: int = 4):
        self.tokenizer = tokenizer
        self.stop_strings = stop_strings
        self.prompt_len = prompt_len
        self.check_every = check_every
        self.finished: list[bool] | None = None
        self.step = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        self.step += 1
        if self.step % self.check_every != 0:
            return False
        batch_size = input_ids.shape[0]
        if self.finished is None:
            self.finished = [False] * batch_size
        tail_start = max(self.prompt_len, input_ids.shape[1] - 16)
        for i in range(batch_size):
            if self.finished[i]:
                continue
            tail_text = self.tokenizer.decode(input_ids[i, tail_start:], skip_special_tokens=True)
            if any(s in tail_text for s in self.stop_strings):
                self.finished[i] = True
        return all(self.finished)


@torch.inference_mode()
def generate_with_hf(
    model,
    tokenizer,
    prompts: list[str],
    spec: PromptSpec,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    batch_size: int,
) -> list[str]:
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _HFStoppingCriteria(StoppingCriteria):
        def __init__(self, inner: FastStopStringsCriteria):
            self.inner = inner

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
            return self.inner(input_ids, scores, **kwargs)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Sort by prompt length to minimize padding overhead, then restore original order.
    indexed_prompts = sorted(enumerate(prompts), key=lambda x: len(x[1]))
    generations: list[str] = [""] * len(prompts)
    total = len(prompts)
    t_start = time.perf_counter()

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_items = indexed_prompts[start:end]
        batch_indices = [idx for idx, _ in batch_items]
        batch_prompts = [p for _, p in batch_items]

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(model.device)
        input_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        if spec.stop_strings is not None:
            criteria = FastStopStringsCriteria(tokenizer, spec.stop_strings, input_len, check_every=4)
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_HFStoppingCriteria(criteria)])

        output_ids = model.generate(**inputs, **gen_kwargs)
        gen_ids = output_ids[:, input_len:]
        batch_texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

        # Truncate right after the first stop string, keeping the stop string in output.
        if spec.stop_strings is not None:
            cleaned = []
            for text in batch_texts:
                cut_idx = None
                for s in spec.stop_strings:
                    idx = text.find(s)
                    if idx != -1:
                        end_idx = idx + len(s)
                        if cut_idx is None or end_idx < cut_idx:
                            cut_idx = end_idx
                cleaned.append(text[:cut_idx] if cut_idx is not None else text)
            batch_texts = cleaned

        for orig_idx, text in zip(batch_indices, batch_texts):
            generations[orig_idx] = text

        elapsed = time.perf_counter() - t_start
        rate = end / elapsed if elapsed > 0 else 0.0
        eta = (total - end) / rate if rate > 0 else 0.0
        print(
            f"  [{spec.name}] generated {end}/{total} ({rate:.2f} ex/s, ETA {eta:.0f}s)",
            flush=True,
        )

    return generations


def write_readable_samples(samples_by_cat: dict[str, list[dict]], out_path: Path) -> None:
    """Write a human-readable text report of sampled Category 1/2/3 outputs for writeup inspection."""
    lines: list[str] = []
    for cat_key, items in samples_by_cat.items():
        lines.append("=" * 80)
        lines.append(f"{cat_key.upper()} ({len(items)} sampled examples)")
        lines.append("=" * 80)
        for rank, rec in enumerate(items, start=1):
            lines.append(
                f"\n--- [{cat_key} #{rank}] idx={rec['index']} | "
                f"gt={rec['ground_truth']} | "
                f"fmt={rec['format_reward']} | ans={rec['answer_reward']} ---"
            )
            lines.append(f"Question: {rec['question']}")
            lines.append("Response:")
            lines.append(rec["response"])
            lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_and_save(
    spec: PromptSpec,
    examples: list[dict],
    prompts: list[str],
    responses: list[str],
    elapsed_seconds: float,
    output_dir: Path,
    num_samples: int = 15,
    sample_seed: int = 42,
) -> dict:
    records = []
    cat_counts = {1: 0, 2: 0, 3: 0}
    total_format = 0.0
    total_answer = 0.0
    total_reward = 0.0

    for idx, (ex, prompt, response) in enumerate(zip(examples, prompts, responses)):
        scores = spec.reward_fn(response, ex["ground_truth"])
        cat = categorize_reward(scores)
        cat_counts[cat] += 1
        total_format += scores["format_reward"]
        total_answer += scores["answer_reward"]
        total_reward += scores["reward"]

        records.append(
            {
                "index": idx,
                "question": ex["question"],
                "answer": ex["answer"],
                "ground_truth": ex["ground_truth"],
                "prompt": prompt,
                "response": response,
                "format_reward": scores["format_reward"],
                "answer_reward": scores["answer_reward"],
                "reward": scores["reward"],
                "category": cat,
            }
        )

    n = len(records)
    summary = {
        "prompt_name": spec.name,
        "total": n,
        "accuracy": total_answer / n if n else 0.0,
        "format_rate": total_format / n if n else 0.0,
        "mean_reward": total_reward / n if n else 0.0,
        "category_1_count": cat_counts[1],
        "category_2_count": cat_counts[2],
        "category_3_count": cat_counts[3],
        "category_1_pct": (100.0 * cat_counts[1] / n) if n else 0.0,
        "category_2_pct": (100.0 * cat_counts[2] / n) if n else 0.0,
        "category_3_pct": (100.0 * cat_counts[3] / n) if n else 0.0,
        "avg_response_chars": sum(len(r["response"]) for r in records) / n if n else 0.0,
        "generation_seconds": elapsed_seconds,
        "examples_per_second": n / elapsed_seconds if elapsed_seconds > 0 else 0.0,
    }

    prompt_out_dir = output_dir / spec.name
    prompt_out_dir.mkdir(parents=True, exist_ok=True)

    with open(prompt_out_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(prompt_out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rng = random.Random(sample_seed)
    samples_by_cat = {}
    for cat in (1, 2, 3):
        cat_recs = [r for r in records if r["category"] == cat]
        k = min(num_samples, len(cat_recs))
        samples_by_cat[f"category_{cat}"] = rng.sample(cat_recs, k) if k > 0 else []

    with open(prompt_out_dir / "samples.json", "w", encoding="utf-8") as f:
        json.dump(samples_by_cat, f, indent=2, ensure_ascii=False)
    write_readable_samples(samples_by_cat, prompt_out_dir / "samples.txt")

    print(
        f"\n=== {spec.name} ===\n"
        f"  Total:       {n}\n"
        f"  Accuracy:    {summary['accuracy']:.4f} ({cat_counts[1]}/{n})\n"
        f"  Format rate: {summary['format_rate']:.4f} ({cat_counts[1] + cat_counts[2]}/{n})\n"
        f"  Category 1 (fmt=1, ans=1): {cat_counts[1]:4d} ({summary['category_1_pct']:5.2f}%)\n"
        f"  Category 2 (fmt=1, ans=0): {cat_counts[2]:4d} ({summary['category_2_pct']:5.2f}%)\n"
        f"  Category 3 (fmt=0, ans=0): {cat_counts[3]:4d} ({summary['category_3_pct']:5.2f}%)\n"
        f"  Time:        {elapsed_seconds:.1f}s ({summary['examples_per_second']:.2f} ex/s)\n"
        f"  Saved to:    {prompt_out_dir}",
        flush=True,
    )
    return summary


def analyze_existing_outputs(output_dir: Path, prompt_names: list[str], num_samples: int) -> None:
    """Re-summarize existing results.jsonl files and print Category 1/2/3 stats."""
    for prompt_name in prompt_names:
        results_path = output_dir / prompt_name / "results.jsonl"
        if not results_path.exists():
            print(f"[skip] {results_path} not found.")
            continue
        records = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line]
        n = len(records)
        c1 = sum(1 for r in records if r["category"] == 1)
        c2 = sum(1 for r in records if r["category"] == 2)
        c3 = sum(1 for r in records if r["category"] == 3)
        print(
            f"\n=== {prompt_name} (from {results_path}) ===\n"
            f"  Total: {n} | Cat1: {c1} ({100*c1/n:.2f}%) | "
            f"Cat2: {c2} ({100*c2/n:.2f}%) | Cat3: {c3} ({100*c3/n:.2f}%)"
        )
        rng = random.Random(42)
        samples_by_cat = {}
        for cat in (1, 2, 3):
            cat_recs = [r for r in records if r["category"] == cat]
            k = min(num_samples, len(cat_recs))
            samples_by_cat[f"category_{cat}"] = rng.sample(cat_recs, k) if k > 0 else []
        write_readable_samples(samples_by_cat, output_dir / prompt_name / "samples.txt")
        print(f"  Updated readable samples: {output_dir / prompt_name / 'samples.txt'}")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate OLMo-2-0425-1B prompting baselines on GSM8K."
    )
    parser.add_argument(
        "--model-path",
        "--model-id",
        dest="model_path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Path to local/Google Drive model directory or HuggingFace model ID.",
    )
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="+",
        default=["question_only", "r1_zero", "r1_zero_three_shot"],
        choices=list(PROMPT_SPECS.keys()),
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="vllm",
        choices=["vllm", "vllm_server", "hf"],
        help=(
            "'vllm': in-process vllm.LLM (recommended for Colab); "
            "'vllm_server': cs336_alignment.vllm_utils.VLLMServer; "
            "'hf': HuggingFace transformers."
        ),
    )
    parser.add_argument("--gpu", type=int, default=0, help="GPU index for vllm_server or hf.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for hf/vllm_server.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=15, help="Samples per category to save.")
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Skip generation and only summarize/export samples from existing results.jsonl.",
    )
    return parser


def main() -> None:
    args = make_parser().parse_args()

    if args.analyze_only:
        analyze_existing_outputs(args.output_dir, args.prompts, args.num_samples)
        return

    model_path, is_local = resolve_model_path(args.model_path)
    examples = load_gsm8k_dataset(args.dataset_path, limit=args.limit)
    print(
        f"Loaded {len(examples)} examples from {args.dataset_path}.\n"
        f"Model: {model_path} (local={is_local}) | Backend: {args.backend} | Dtype: {args.dtype}",
        flush=True,
    )

    all_summaries = {}

    if args.backend == "vllm":
        from vllm import LLM

        llm = LLM(
            model=model_path,
            dtype=args.dtype,
            seed=args.seed,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_prefix_caching=True,
        )
        for prompt_name in args.prompts:
            spec = PROMPT_SPECS[prompt_name]
            prompts = format_prompts(examples, spec.prompt_path)
            t0 = time.perf_counter()
            responses = generate_with_vllm_offline(
                llm=llm,
                prompts=prompts,
                spec=spec,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                seed=args.seed,
            )
            elapsed = time.perf_counter() - t0
            all_summaries[prompt_name] = evaluate_and_save(
                spec=spec,
                examples=examples,
                prompts=prompts,
                responses=responses,
                elapsed_seconds=elapsed,
                output_dir=args.output_dir,
                num_samples=args.num_samples,
            )

    elif args.backend == "vllm_server":
        from cs336_alignment.vllm_utils import VLLMServer

        server = VLLMServer(
            model_id=model_path,
            gpu=args.gpu,
            seed=args.seed,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        server.start()
        try:
            for prompt_name in args.prompts:
                spec = PROMPT_SPECS[prompt_name]
                prompts = format_prompts(examples, spec.prompt_path)
                t0 = time.perf_counter()
                responses = generate_with_vllm_server(
                    server=server,
                    prompts=prompts,
                    spec=spec,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                    batch_size=args.batch_size,
                )
                elapsed = time.perf_counter() - t0
                all_summaries[prompt_name] = evaluate_and_save(
                    spec=spec,
                    examples=examples,
                    prompts=prompts,
                    responses=responses,
                    elapsed_seconds=elapsed,
                    output_dir=args.output_dir,
                    num_samples=args.num_samples,
                )
        finally:
            server.stop()

    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=is_local)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch_dtype,
            attn_implementation="sdpa",
            local_files_only=is_local,
        ).to(device)
        model.eval()

        for prompt_name in args.prompts:
            spec = PROMPT_SPECS[prompt_name]
            prompts = format_prompts(examples, spec.prompt_path)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            responses = generate_with_hf(
                model=model,
                tokenizer=tokenizer,
                prompts=prompts,
                spec=spec,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                seed=args.seed,
                batch_size=args.batch_size,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            all_summaries[prompt_name] = evaluate_and_save(
                spec=spec,
                examples=examples,
                prompts=prompts,
                responses=responses,
                elapsed_seconds=elapsed,
                output_dir=args.output_dir,
                num_samples=args.num_samples,
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "all_summaries.json", "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nSaved all summaries to {args.output_dir / 'all_summaries.json'}", flush=True)


if __name__ == "__main__":
    main()
