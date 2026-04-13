"""
Process JSON files to keep only the label with highest helpfulness score
when a thinking step has multiple labels.

For each step in thinking_step:
- If only one label, keep it as is
- If multiple labels, select the one with the highest helpfulness score
"""

import json
import os
from typing import List, Any, Dict


def process_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Process a single item: for each step with multiple labels,
    keep only the one with the highest helpfulness score.
    
    Args:
        item: A dict containing 'thinking_step' and 'thinking_helpness'
    
    Returns:
        Modified item with single label per step (highest helpfulness)
    """
    if "thinking_step" not in item or "thinking_helpness" not in item:
        return item
    
    thinking_step = item["thinking_step"]
    thinking_helpness = item["thinking_helpness"]
    
    if len(thinking_step) != len(thinking_helpness):
        # Mismatched lengths, return as is
        return item
    
    new_thinking_step = []
    new_thinking_helpness = []
    
    for step_labels, step_scores in zip(thinking_step, thinking_helpness):
        if len(step_labels) == 1:
            # Only one label, keep as is
            new_thinking_step.append(step_labels)
            new_thinking_helpness.append(step_scores)
        elif len(step_labels) > 1 and len(step_labels) == len(step_scores):
            # Multiple labels, select the one with highest helpfulness
            max_idx = 0
            max_score = step_scores[0]
            for i, score in enumerate(step_scores):
                if score > max_score:
                    max_score = score
                    max_idx = i
            # Keep only the best label
            new_thinking_step.append([step_labels[max_idx]])
            new_thinking_helpness.append([step_scores[max_idx]])
        else:
            # Mismatched lengths within step, keep as is
            new_thinking_step.append(step_labels)
            new_thinking_helpness.append(step_scores)
    
    item["thinking_step"] = new_thinking_step
    item["thinking_helpness"] = new_thinking_helpness
    
    return item


def process_file(input_path: str) -> str:
    """
    Process a JSON file and save to a new file with '_single_label' suffix.
    
    Args:
        input_path: Path to input JSON file
    
    Returns:
        Path to the output file
    """
    # Generate output path
    dir_name = os.path.dirname(input_path)
    base_name = os.path.basename(input_path)
    name, ext = os.path.splitext(base_name)
    output_path = os.path.join(dir_name, f"{name}_single_label{ext}")
    
    # Load data
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    # Process each item
    processed_data = [process_item(item) for item in data]
    
    # Count statistics
    total_steps = 0
    multi_label_steps = 0
    for item in data:
        if "thinking_step" in item:
            for step in item["thinking_step"]:
                total_steps += 1
                if len(step) > 1:
                    multi_label_steps += 1
    
    # Save processed data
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
    # File lists
    file_list_true_good = [
        '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/nq_open_train/gpt5/ready/thinking_true_no_thinking_false_annotation_convert_good.json',
        '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/sciq_train/gpt5/ready/thinking_true_no_thinking_false_annotation_convert_good.json'
    ]
    file_list_true_bad = [
        '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/nq_open_train/gpt5/ready/thinking_true_no_thinking_false_annotation_convert_bad.json',
        '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/sciq_train/gpt5/ready/thinking_true_no_thinking_false_annotation_convert_bad.json'
    ]
    file_list_false = [
        '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/nq_open_train/gpt5/ready/thinking_false_no_thinking_true_annotation_convert.json',
        '/oceanfs/xmwang_pkg/workspace/vllm_sampling/tmp/sciq_train/gpt5/ready/thinking_false_no_thinking_true_annotation_convert.json'
    ]
    
    all_files = file_list_true_good + file_list_true_bad + file_list_false
    
    print("=" * 60)
    print("Processing JSON files: selecting highest helpfulness label")
    print("=" * 60)
    print()
    
    for file_path in all_files:
        if os.path.exists(file_path):
            process_file(file_path)
        else:
            print(f"File not found: {file_path}")
            print()
    
    print("=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
