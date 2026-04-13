"""Markov reasoning space: states, transition estimation, and soft EM."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

STATES = [
    "start",
    "framing",
    "retrieval",
    "categorization",
    "decomposition",
    "comparison",
    "analogy",
    "case_analysis",
    "chaining",
    "causal_reasoning",
    "synthesis",
    "explanation",
    "evaluation",
    "self_verification",
    "backtracking",
    "summarization",
    "stop",
]


def stationary(P: np.ndarray, max_iter: int = 256, tol: float = 1e-12) -> np.ndarray:
    K = P.shape[0]
    pi = np.ones(K) / K
    for _ in range(max_iter):
        new = pi @ P
        if np.linalg.norm(new - pi, 1) < tol:
            break
        pi = new
    s = pi.sum()
    return pi / s if s > 0 else np.ones(K) / K


def dirichlet_posterior_mean(
    counts: np.ndarray,
    allowed: np.ndarray | None = None,
    alpha_val: float = 0.5,
) -> np.ndarray:
    C = np.array(counts, dtype=float, copy=True)
    K = C.shape[0]
    if allowed is None:
        A = np.full_like(C, alpha_val, dtype=float)
    else:
        A = np.where(allowed, alpha_val, 0.0)
        C = np.where(allowed, C, 0.0)

    num = C + A
    den = num.sum(axis=1, keepdims=True)
    P = np.zeros_like(num)
    np.divide(num, den, out=P, where=(den > 0))
    for i in range(K):
        if den[i, 0] == 0:
            if allowed is None:
                P[i] = 1.0 / K
            else:
                mask = allowed[i]
                if mask.any():
                    P[i, mask] = 1.0 / mask.sum()
    return P


def fit_soft_em(
    obs: list[tuple[Any, Any]],
    K: int,
    allowed: np.ndarray | None = None,
    max_iter: int = 5,
    tol: float = 1e-4,
    damping: float = 0.6,
    rho_mode: str = "uniform",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if allowed is None:
        allowed = np.ones((K, K), dtype=bool)
    else:
        allowed = allowed.astype(bool, copy=True)

    pairs_list = []
    IJ_sizes = []
    for (I, J) in obs:
        I = list(I)
        J = list(J)
        pairs = [(a, b) for a in I for b in J if allowed[a, b]]
        pairs_list.append(pairs)
        IJ_sizes.append((len(I), len(J)))

    P = dirichlet_posterior_mean(np.zeros((K, K)), allowed=allowed, alpha_val=1.0)
    last = P.copy()

    for _ in range(max_iter):
        if rho_mode == "pi":
            pi = stationary(P)
        C = np.zeros((K, K), dtype=float)

        for (I_J, pairs, sizes) in zip(obs, pairs_list, IJ_sizes):
            if not pairs:
                continue
            I, J = I_J
            I = list(I)
            J = list(J)

            if rho_mode == "pi":
                s = sum(pi[a] for a in I)
                rho = {a: (pi[a] / s) if s > 0 else 1.0 / len(I) for a in I}
            else:
                rho = {a: 1.0 / len(I) for a in I}

            omega = {b: 1.0 / len(J) for b in J}

            ws = [rho[a] * P[a, b] * omega[b] for (a, b) in pairs]
            s = sum(ws)
            if s <= 0:
                rs = [1.0 / len(pairs)] * len(pairs)
            else:
                rs = [w / s for w in ws]

            for (a, b), r_ab in zip(pairs, rs):
                C[a, b] += r_ab

        P_new = dirichlet_posterior_mean(C, allowed=allowed, alpha_val=0.1)
        P = (1 - damping) * P + damping * P_new

        if np.max(np.abs(P - last)) < tol:
            break
        last = P.copy()

    alpha_post = (np.where(allowed, 0.1, 0.0)) + C
    return P, alpha_post, C


def load_json(file_path: str) -> tuple[list, list, list, list]:
    thinking_step: list = []
    thinking_helpness: list = []
    label: list = []
    kto_tag: list = []
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    for item in data:
        thinking_step.append(item["thinking_step"])
        thinking_helpness.append(item["thinking_helpness"])
        label.append(item["label"])
        kto_tag.append(item["kto_tag"])

    return thinking_step, thinking_helpness, label, kto_tag


class Space:
    """Builds a weighted transition matrix from thinking-step annotations."""

    @staticmethod
    def _normalize_state_name(state: str) -> str:
        return str(state).lower().replace("explination", "explanation")

    def __init__(
        self,
        thinking_step: list,
        thinking_helpness: list,
        label: list,
        kto_tag: list,
    ) -> None:
        self.thinking_step = thinking_step
        self.thinking_helpness = thinking_helpness
        self.label = label
        self.kto_tag = kto_tag

        self.states = list(STATES)
        self.state_to_index = {state: i for i, state in enumerate(self.states)}

        self.state_count = {state: 0 for state in self.states}
        total_span = 0
        for step_sequence in self.thinking_step:
            total_span += len(step_sequence)
            for state in step_sequence:
                for item in state:
                    normalized = self._normalize_state_name(item)
                    if normalized in self.state_count:
                        self.state_count[normalized] += 1
                    else:
                        logger.warning(
                            "State %r is not in STATES; skipping count.", item
                        )

        logger.debug("total_span=%s state_count=%s", total_span, self.state_count)

        self.transfer_matrix = self._transfer_analysis(weight_mod="helpness")[
            "transition_matrix"
        ]
        self.transfer_matrix_with_em = self._compute_weight_em()

    def _assure_state(self, states: list) -> bool:
        return all(
            self._normalize_state_name(state) in self.states for state in states
        )

    def _select_valid_state(
        self, states: list, ratio: list[float]
    ) -> tuple[list[str], list[float]]:
        assert len(states) == len(ratio)
        valid_states: list[str] = []
        valid_ratio: list[float] = []
        for state, r in zip(states, ratio):
            normalized = self._normalize_state_name(state)
            if normalized in self.states:
                valid_states.append(normalized)
                valid_ratio.append(r)
        if not valid_ratio:
            return [], []
        total = sum(valid_ratio)
        valid_ratio = [r / total for r in valid_ratio]
        return valid_states, valid_ratio

    def _compute_weight(self, mod: str, helpness_list: list) -> list[list[float]]:
        if mod == "naive":
            weight = []
            for _state in helpness_list:
                w = 1.0 / len(helpness_list)
                weight.append([w] * len(helpness_list))
        elif mod == "helpness":
            weight = []
            for state in helpness_list:
                total = sum(state)
                if total == 0:
                    w_list = [1.0 / len(state) for _ in state]
                else:
                    w_list = [w / total for w in state]
                assert abs(sum(w_list) - 1.0) < 1e-9, (
                    f"sum of w_list is {sum(w_list)} for {w_list}"
                )
                weight.append(w_list)
        else:
            raise ValueError(f"Unknown weight mod: {mod!r}")

        return weight

    def _get_transition_candidates(self) -> list[tuple[list[int], list[int]]]:
        transition_list: list[tuple[list[int], list[int]]] = []

        for step_sequence in self.thinking_step:
            if not step_sequence:
                continue

            start_step = [self.state_to_index["start"]]
            current_step = [
                self.state_to_index[self._normalize_state_name(s)]
                for s in step_sequence[0]
            ]
            transition_list.append((start_step, current_step))
            for i in range(len(step_sequence)):
                if i == len(step_sequence) - 1:
                    next_step = [self.state_to_index["stop"]]
                else:
                    next_step = [
                        self.state_to_index[self._normalize_state_name(s)]
                        for s in step_sequence[i + 1]
                    ]
                current_step = [
                    self.state_to_index[self._normalize_state_name(s)]
                    for s in step_sequence[i]
                ]

                transition_list.append((current_step, next_step))

        logger.debug("transition_list length=%s", len(transition_list))
        return transition_list

    def _compute_weight_em(self) -> np.ndarray:
        transition_list = self._get_transition_candidates()
        K = len(self.states)
        allowed = np.ones((K, K), dtype=bool)

        allowed[:, 0] = False

        allowed[K - 1, :] = False
        allowed[K - 1, K - 1] = True

        P_em_c, _alpha_post_em_c, _C_em_c = fit_soft_em(
            obs=transition_list,
            K=K,
            allowed=allowed,
            max_iter=5,
            tol=1e-6,
            damping=0.6,
            rho_mode="uniform",
        )
        return P_em_c

    def _count_state_transitions(self, weight_mod: str = "helpness") -> dict:
        transition_counts: dict[str, dict[str, float]] = {}
        for from_state in self.states:
            transition_counts[from_state] = {}
            for to_state in self.states:
                transition_counts[from_state][to_state] = 0.0

        for idx, step_sequence in enumerate(self.thinking_step):
            if not step_sequence:
                continue

            weight = self._compute_weight(weight_mod, self.thinking_helpness[idx])

            first_step = step_sequence[0]
            if isinstance(first_step, list):
                ratio = weight[0]
                if not self._assure_state(first_step):
                    logger.warning(
                        "first_step %s not fully in STATES; filtering.", first_step
                    )
                    first_step, ratio = self._select_valid_state(first_step, ratio)
                for j, state in enumerate(first_step):
                    normalized = self._normalize_state_name(state)
                    transition_counts["start"][normalized] += ratio[j]

            for i in range(len(step_sequence) - 1):
                current_step = step_sequence[i]
                next_step = step_sequence[i + 1]

                current_ratio = weight[i]
                next_ratio = weight[i + 1]

                current_states = (
                    current_step if isinstance(current_step, list) else [current_step]
                )
                current_states = [
                    self._normalize_state_name(s) for s in current_states
                ]
                next_states = next_step if isinstance(next_step, list) else [next_step]
                next_states = [self._normalize_state_name(s) for s in next_states]

                if not self._assure_state(current_states):
                    logger.warning(
                        "current_states %s not fully in STATES; filtering.",
                        current_states,
                    )
                    current_states, current_ratio = self._select_valid_state(
                        current_states, current_ratio
                    )
                if not self._assure_state(next_states):
                    logger.warning(
                        "next_states %s not fully in STATES; filtering.", next_states
                    )
                    next_states, next_ratio = self._select_valid_state(
                        next_states, next_ratio
                    )

                for j, from_state in enumerate(current_states):
                    for k, to_state in enumerate(next_states):
                        transition_counts[from_state][to_state] += (
                            current_ratio[j] * next_ratio[k]
                        )

            last_step = step_sequence[-1]
            last_states = last_step if isinstance(last_step, list) else [last_step]
            last_ratio = weight[-1]

            if not self._assure_state(last_states):
                logger.warning(
                    "last_states %s not fully in STATES; filtering.", last_states
                )
                last_states, last_ratio = self._select_valid_state(
                    last_states, last_ratio
                )
            for j, state in enumerate(last_states):
                normalized = self._normalize_state_name(state)
                transition_counts[normalized]["stop"] += last_ratio[j]

        return transition_counts

    def _compute_transition_matrix(
        self, transition_counts: dict, smooth: float = 0.00
    ) -> tuple[np.ndarray, dict[str, int]]:
        state_to_index = {state: i for i, state in enumerate(self.states)}

        matrix_size = len(self.states)
        transition_matrix = np.zeros((matrix_size, matrix_size))

        transition_matrix[state_to_index["start"]][state_to_index["start"]] = 0.0
        transition_matrix[state_to_index["stop"]][state_to_index["stop"]] = 1.0

        for from_state, to_states in transition_counts.items():
            from_idx = state_to_index[from_state]

            total_count = sum(to_states.values())

            if total_count > 0:
                for to_state, count in to_states.items():
                    to_idx = state_to_index[to_state]
                    transition_matrix[from_idx][to_idx] = (count + smooth) / (
                        total_count + smooth * matrix_size
                    )

        stop_idx = state_to_index["stop"]
        for from_idx in range(matrix_size):
            if from_idx == stop_idx:
                transition_matrix[from_idx][from_idx] = 1.0
                transition_matrix[from_idx][:stop_idx] = 0.0
            else:
                transition_matrix[from_idx][state_to_index["start"]] = 0.0
                tail = transition_matrix[from_idx][1:]
                row_sum = tail.sum()
                if row_sum > 0:
                    transition_matrix[from_idx][1:] = tail / row_sum

        return transition_matrix, state_to_index

    def _transfer_analysis(
        self, weight_mod: str = "helpness", smooth: float = 0.01
    ) -> dict:
        transition_counts = self._count_state_transitions(weight_mod)
        transition_matrix, state_to_index = self._compute_transition_matrix(
            transition_counts, smooth
        )
        return {
            "transition_counts": transition_counts,
            "transition_matrix": transition_matrix,
            "state_to_index": state_to_index,
        }
