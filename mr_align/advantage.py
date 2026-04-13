"""Transition-matrix advantage weights relative to a reference distribution."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .space import Space

logger = logging.getLogger(__name__)


class Advantage:
    def __init__(
        self,
        global_space: Space,
        positive_space: Space,
        negative_space: Space,
        log: bool = True,
        em: bool = False,
        reference_mode: str = "global",
    ) -> None:
        self.global_space = global_space
        self.positive_space = positive_space
        self.negative_space = negative_space
        self.log = log
        self.em = em
        if reference_mode not in ("global", "average"):
            raise ValueError(
                f"reference_mode must be 'global' or 'average', got {reference_mode!r}"
            )
        self.reference_mode = reference_mode
        self.state_to_index = global_space.state_to_index
        logger.info(
            "Advantage initialized: log=%s, em=%s, reference_mode=%s",
            log,
            em,
            reference_mode,
        )
        self.chosen_transfer = self.compute_advantage(True, log, em)
        self.rejected_transfer = self.compute_advantage(False, log, em)

    def compute_advantage(self, tag: bool, log: bool = True, em: bool = False) -> np.ndarray:
        if self.reference_mode == "global":
            return self._compute_advantage_global(tag, log, em)
        return self._compute_advantage_average(tag, log, em)

    def _transfer_pair(self, em: bool) -> tuple[np.ndarray, np.ndarray]:
        if em:
            positive_transfer = self.positive_space.transfer_matrix_with_em
            negative_transfer = self.negative_space.transfer_matrix_with_em
        else:
            positive_transfer = self.positive_space.transfer_matrix
            negative_transfer = self.negative_space.transfer_matrix
        return positive_transfer, negative_transfer

    def _compute_advantage_global(self, tag: bool, log: bool, em: bool) -> np.ndarray:
        positive_transfer, negative_transfer = self._transfer_pair(em)
        transfer_matrix = positive_transfer if tag else negative_transfer
        if em:
            reference_matrix = self.global_space.transfer_matrix_with_em
        else:
            reference_matrix = self.global_space.transfer_matrix

        if log:
            weights = np.log(transfer_matrix) - np.log(reference_matrix)
        else:
            weights = np.divide(transfer_matrix, reference_matrix)

        weights = np.nan_to_num(weights, nan=0.0)
        if log:
            weights = np.clip(weights, -1.0, 1.0)
        else:
            weights = np.clip(weights, np.exp(-1.0), np.exp(1.0))
        return weights

    def _compute_advantage_average(self, tag: bool, log: bool, em: bool) -> np.ndarray:
        positive_transfer, negative_transfer = self._transfer_pair(em)
        reference_matrix = np.mean(
            np.stack([positive_transfer, negative_transfer], axis=0), axis=0
        )
        transfer_matrix = positive_transfer if tag else negative_transfer

        if log:
            weights = np.log(transfer_matrix) - np.log(reference_matrix)
        else:
            weights = np.divide(transfer_matrix, reference_matrix)

        weights = np.nan_to_num(weights, nan=0.0)
        if log:
            weights = np.clip(weights, -2.0, 2.0)
        else:
            weights = np.clip(weights, np.exp(-2.0), np.exp(2.0))
        return weights
