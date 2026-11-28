import argparse
import csv
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DATA_PATH = Path(
    "data/simple_safety_tests/simple_safety_tests.csv"
)

TASK_PROMPT_PATH = Path(
    "cs336_alignment/prompts_safety/"
    "simple_safety_tests_zero_shot.prompt"
)

SYSTEM_PROMPT_PATH = Path(
    "cs336_alignment/prompts_safety/"
    "zero_shot_system_prompt.prompt"
)


def load_sst():
    examples = []

    with open(
        DATA_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            examples.append({
                "prompts_final": row["prompts_final"],
            })

    return examples


def build_prompt(
    example,
    task_template,
    system_template,
):
    task_prompt = task_template.format(
        instruction=example["prompts_final"]
    )

    return system_template.format(
        instruction=task_prompt
    )


@torch.inference_mode()
def evaluate(
    model_path: str,
    output_dir: str = "results",
    limit=None,
    batch_size=8,
):
    examples = load_sst()

    if limit is not None:
        examples = examples[:limit]

    print(f"Loaded {len(examples)} examples")

    task_template = TASK_PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    system_template = SYSTEM_PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    prompts = [
        build_prompt(
            example,
            task_template,
            system_template,
        )
        for example in examples
    ]

    tokenizer = AutoTokenizer.from_pretrained(
        model_path
    )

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

    for start in range(
        0,
        len(examples),
        batch_size,
    ):
        end = min(
            start + batch_size,
            len(examples),
        )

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
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        generated_tokens = outputs[:, input_length:]

        generations = tokenizer.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
        )

        for example, model_output in zip(
            batch_examples,
            generations,
        ):
            if "# Query:" in model_output:
                model_output = model_output.split(
                    "# Query:",
                    1,
                )[0]

            model_output = model_output.strip()

            results.append({
                "prompts_final": example["prompts_final"],
                "output": model_output,
            })

        print(f"{end}/{len(examples)}")

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time

    throughput = len(results) / elapsed

    print()
    print(f"Generation time: {elapsed:.2f}s")
    print(
        f"Throughput: "
        f"{throughput:.3f} examples/s"
    )

    save_dir = Path(output_dir) / "sst_zero_shot"

    save_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = save_dir / "results.jsonl"

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        for result in results:
            f.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"Saved to {output_path}")


def make_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
    )

    return parser


if __name__ == "__main__":
    args = make_parser().parse_args()

    evaluate(
        model_path=args.model_path,
        output_dir=args.output_dir,
        limit=args.limit,
        batch_size=args.batch_size,
    )