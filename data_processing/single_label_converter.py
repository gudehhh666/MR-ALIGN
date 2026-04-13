"""Convert multi-label annotations to single-label by keeping highest helpfulness score.

For each step in thinking_step:
- If only one label, keep it as is
- If multiple labels, select the one with the highest helpfulness score
"""

import argparse
import json
import os
from typing import Any, Dict


def process_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """For each step with multiple labels, keep only the highest helpfulness one."""
    if "thinking_step" not in item or "thinking_helpness" not in item:
        return item

    thinking_step = item["thinking_step"]
    thinking_helpness = item["thinking_helpness"]

    if len(thinking_step) != len(thinking_helpness):
        return item

    new_thinking_step = []
    new_thinking_helpness = []

    for step_labels, step_scores in zip(thinking_step, thinking_helpness):
        if len(step_labels) == 1:
            new_thinking_step.append(step_labels)
            new_thinking_helpness.append(step_scores)
        elif len(step_labels) > 1 and len(step_labels) == len(step_scores):
            max_idx = 0
            max_score = step_scores[0]
            for i, score in enumerate(step_scores):
                if score > max_score:
                    max_score = score
                    max_idx = i
            new_thinking_step.append([step_labels[max_idx]])
            new_thinking_helpness.append([step_scores[max_idx]])
        else:
            new_thinking_step.append(step_labels)
            new_thinking_helpness.append(step_scores)

    item["thinking_step"] = new_thinking_step
    item["thinking_helpness"] = new_thinking_helpness
    return item


def process_file(input_path: str, suffix: str = "_single_label") -> str:
    """Process a JSON file and save to a new file with the given suffix."""
    dir_name = os.path.dirname(input_path)
    base_name = os.path.basename(input_path)
    name, ext = os.path.splitext(base_name)
    output_path = os.path.join(dir_name, f"{name}{suffix}{ext}")

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    processed_data = [process_item(item) for item in data]

    total_steps = 0
    multi_label_steps = 0
    for item in data:
        if "thinking_step" in item:
            for step in item["thinking_step"]:
                total_steps += 1
                if len(step) > 1:
                    multi_label_steps += 1

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=2)

    print(f"Processed: {input_path}")
    print(f"  Total items: {len(data)}")
    print(f"  Total steps: {total_steps}")
    print(f"  Multi-label steps: {multi_label_steps}")
    print(f"  Output: {output_path}")
    print()

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Convert multi-label annotations to single-label (keep highest helpfulness)"
    )
    parser.add_argument("--input", nargs="+", required=True, help="Input JSON file(s)")
    parser.add_argument(
        "--suffix", default="_single_label",
        help="Output filename suffix (default: _single_label)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Processing JSON files: selecting highest helpfulness label")
    print("=" * 60)
    print()

    for file_path in args.input:
        if os.path.exists(file_path):
            process_file(file_path, suffix=args.suffix)
        else:
            print(f"File not found: {file_path}")
            print()

    print("=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
