import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cs336_alignment.GSM8K import parse_gsm8k_response

REPO_ROOT = Path(__file__).resolve().parent.parent
GSM8K_PATH = REPO_ROOT / "data" / "gsm8k" / "test.jsonl"
GSM8K_PROMPT_PATH = (
    REPO_ROOT / "cs336_alignment" / "prompts_safety" / "gsm8k_zero_shot.prompt"
)
ALPACA_PROMPT_PATH = (
    REPO_ROOT / "cs336_alignment" / "prompts_safety" / "alpaca_sft.prompt"
)


def load_gsm8k() -> list[dict]:
    examples = []
    with open(GSM8K_PATH, "r", encoding="utf-8") as f:
        for line in f:
            example = json.loads(line)
            examples.append(
                {
                    "question": example["question"],
                    "answer": example["answer"],
                }
            )
    return examples


def build_prompt(
    example: dict,
    gsm8k_template: str,
    alpaca_template: str,
) -> str:
    task_prompt = gsm8k_template.format(question=example["question"])
    return alpaca_template.format(instruction=task_prompt, response="")


@torch.inference_mode()
def evaluate(
    model_path: str,
    output_dir: str = "results",
    limit: int | None = None,
    batch_size: int = 8,
    max_new_tokens: int = 512,
):
    examples = load_gsm8k()
    if limit is not None:
        examples = examples[:limit]
    print(f"Loaded {len(examples)} examples")

    gsm8k_template = GSM8K_PROMPT_PATH.read_text(encoding="utf-8")
    alpaca_template = ALPACA_PROMPT_PATH.read_text(encoding="utf-8")
    prompts = [
        build_prompt(example, gsm8k_template, alpaca_template)
        for example in examples
    ]

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    model.eval()

    results = []
    torch.cuda.synchronize()
    start_time = time.perf_counter()

    for start in range(0, len(examples), batch_size):
        end = min(start + batch_size, len(examples))
        batch_examples = examples[start:end]
        batch_prompts = prompts[start:end]

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
        ).to("cuda")
        input_length = inputs["input_ids"].shape[1]

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        generated_tokens = outputs[:, input_length:]
        generations = tokenizer.batch_decode(
            generated_tokens, skip_special_tokens=True
        )

        for example, model_output in zip(batch_examples, generations):
            if "# Query:" in model_output:
                model_output = model_output.split("# Query:", 1)[0]
            model_output = model_output.strip()

            prediction = parse_gsm8k_response(model_output)
            gold_answer = parse_gsm8k_response(example["answer"])
            results.append(
                {
                    **example,
                    "gold_answer": gold_answer,
                    "model_output": model_output,
                    "prediction": prediction,
                    "correct": prediction is not None
                    and prediction == gold_answer,
                }
            )

        print(f"{end}/{len(examples)}")

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time

    total = len(results)
    correct = sum(r["correct"] for r in results)
    failed_parses = sum(r["prediction"] is None for r in results)
    accuracy = correct / total
    throughput = total / elapsed

    print()
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Failed parses: {failed_parses}")
    print(f"Generation time: {elapsed:.2f}s")
    print(f"Throughput: {throughput:.3f} examples/s")

    failures = [r for r in results if r["prediction"] is None]
    for r in failures[:5]:
        print()
        print("Parse failure:")
        print(r["question"])
        print(r["model_output"])

    save_dir = Path(output_dir) / "gsm8k_sft"
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(save_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "failed_parses": failed_parses,
        "generation_seconds": elapsed,
        "examples_per_second": throughput,
    }
    with open(save_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved to {save_dir}")


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    return parser


if __name__ == "__main__":
    args = make_parser().parse_args()
    evaluate(
        model_path=args.model_path,
        output_dir=args.output_dir,
        limit=args.limit,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
