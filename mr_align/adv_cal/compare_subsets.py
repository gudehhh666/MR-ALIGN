import numpy as np

import sys
sys.path.append('/oceanfs/xmwang_pkg/workspace/vllm_sampling/adv_cal')
from compute_crf_em_rebuttal import Space, load_jsonl_thinking


def build_space_from_jsonl(path: str) -> Space:
    """Build a Space object from a JSONL file of thinking annotations."""
    thinking_step, thinking_helpness, label, kto_tag = load_jsonl_thinking(path)
    print(f"Loaded {len(thinking_step)} examples from {path}")
    return Space(thinking_step, thinking_helpness, label, kto_tag)


def summarize_pairwise_diff(
    A: np.ndarray,
    B: np.ndarray,
    state_names,
    name_a: str,
    name_b: str,
) -> None:
    """Print summary statistics of differences between two transition matrices."""
    diff = np.abs(A - B)
    frob = np.linalg.norm(diff)
    mean_abs = float(diff.mean())
    # L1 metrics
    row_l1 = diff.sum(axis=1)
    total_l1 = float(diff.sum())
    max_diff = float(diff.max())
    max_idx = np.unravel_index(np.argmax(diff), diff.shape)
    i, j = max_idx
    from_state = state_names[i]
    to_state = state_names[j]

    print()
    print(f"==== Transition matrix difference: {name_a} vs {name_b} ====")
    print(f"Frobenius_norm\t{frob:.6e}")
    print(f"mean_abs_diff\t{mean_abs:.6e}")
    print(f"total_L1_diff\t{total_l1:.6e}")
    print("row_L1_diff:")
    for idx, val in enumerate(row_l1):
        print(f"{state_names[idx]}\t{float(val):.6e}")
    print(
        f"max_abs_diff\t{max_diff:.6e}\tfrom_state={from_state}\tto_state={to_state}\t"
        f"{name_a}_p={A[i, j]:.6e}\t{name_b}_p={B[i, j]:.6e}"
    )

    # Print top-10 differing transitions for inspection
    flat_indices = np.argsort(diff.ravel())[::-1][:10]
    print("top10_transition_diffs\tfrom_state\tto_state\tp_a\tp_b\tabs_diff")
    for idx in flat_indices:
        ii, jj = np.unravel_index(idx, diff.shape)
        print(
            f"{state_names[ii]}->{state_names[jj]}\t"
            f"{A[ii, jj]:.6e}\t{B[ii, jj]:.6e}\t{diff[ii, jj]:.6e}"
        )


def main() -> None:
    """Compare transition matrices for anchor, file_a, and file_b 2000-example subsets."""
    anchor_subset_path = (
        "/oceanfs/xmwang_pkg/workspace/vllm_sampling/Final_training_data/consistence/aligned/top30_lenient_subset_2000_ranked_by_anchor_vs_file_a_aligned.jsonl"
    )
    file_a_subset_path = (
        "/oceanfs/xmwang_pkg/workspace/vllm_sampling/Final_training_data/consistence/aligned/top30_lenient_subset_2000_file_a_ranked_by_anchor_vs_file_a_aligned.jsonl"
    )
    file_b_subset_path = (
        "/oceanfs/xmwang_pkg/workspace/vllm_sampling/Final_training_data/consistence/aligned/top30_lenient_subset_2000_file_b_ranked_by_anchor_vs_file_a_aligned.jsonl"
    )

    print("========== Building Space for anchor subset ==========")
    anchor_space = build_space_from_jsonl(anchor_subset_path)
    print("========== Building Space for file_a subset ==========")
    file_a_space = build_space_from_jsonl(file_a_subset_path)
    print("========== Building Space for file_b subset ==========")
    file_b_space = build_space_from_jsonl(file_b_subset_path)

    # Use EM-based transition matrices for comparison
    M_anchor = anchor_space.transfer_matrix_with_em
    M_file_a = file_a_space.transfer_matrix_with_em
    M_file_b = file_b_space.transfer_matrix_with_em
    state_names = list(anchor_space.state_to_index.keys())

    summarize_pairwise_diff(M_anchor, M_file_a, state_names, "anchor", "file_a")
    summarize_pairwise_diff(M_anchor, M_file_b, state_names, "anchor", "file_b")
    summarize_pairwise_diff(M_file_a, M_file_b, state_names, "file_a", "file_b")


if __name__ == "__main__":
    main()


