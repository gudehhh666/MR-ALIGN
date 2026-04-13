"""Unified entry point for building spaces and Advantage from annotation JSON."""

from __future__ import annotations

import logging
import os

from mr_align.advantage import Advantage
from mr_align.space import Space, load_json

logger = logging.getLogger(__name__)

_SUBDIRS = ("nq_open_train", "sciq_train")

_FILE_TRUE_GOOD = "thinking_true_no_thinking_false_annotation_convert_good.json"
_FILE_TRUE_BAD = "thinking_true_no_thinking_false_annotation_convert_bad.json"
_FILE_FALSE = "thinking_false_no_thinking_true_annotation_convert.json"
_FILE_UNCERTAIN = "uncertain_annotation_convert.json"


def _filename_with_single_label(filename: str) -> str:
    if filename.endswith(".json"):
        return filename[:-5] + "_single_label.json"
    return filename


def _role_paths(data_dir: str, filename: str, single_label: bool) -> list[str]:
    name = _filename_with_single_label(filename) if single_label else filename
    return [os.path.join(data_dir, subdir, name) for subdir in _SUBDIRS]


def _collect_file_list(
    data_dir: str, data_flag: str, single_label: bool
) -> list[str]:
    paths_true_good = _role_paths(data_dir, _FILE_TRUE_GOOD, single_label)
    paths_true_bad = _role_paths(data_dir, _FILE_TRUE_BAD, single_label)
    paths_false = _role_paths(data_dir, _FILE_FALSE, single_label)
    paths_uncertain = _role_paths(data_dir, _FILE_UNCERTAIN, single_label)

    if data_flag == "ALL_NO_OOD":
        file_list = paths_true_good + paths_true_bad + paths_false
    elif data_flag == "ALL":
        file_list = paths_true_good + paths_true_bad + paths_uncertain + paths_false
    elif data_flag == "POSITIVE":
        file_list = paths_true_good + paths_uncertain + paths_false
    elif data_flag == "POSITIVE_NO_OOD":
        file_list = paths_true_good + paths_false
    else:
        logger.info(
            "Unknown data_flag %r; using ALL_NO_OOD.", data_flag
        )
        file_list = paths_true_good + paths_true_bad + paths_false

    return file_list


def construct_space(
    log: bool = True,
    em: bool = False,
    reference_mode: str = "global",
    single_label: bool = False,
    data_dir: str | None = None,
    data_flag: str | None = None,
    label_threshold: float = 7.0,
) -> Advantage:
    resolved_data_dir = (
        data_dir if data_dir is not None else os.environ.get("DATA_DIR", "data")
    )
    resolved_flag = (
        data_flag
        if data_flag is not None
        else os.environ.get("DATA_FLAG", "ALL_NO_OOD")
    )

    logger.info(
        "construct_space: data_dir=%s, data_flag=%s, single_label=%s, "
        "label_threshold=%s, reference_mode=%s, log=%s, em=%s",
        resolved_data_dir,
        resolved_flag,
        single_label,
        label_threshold,
        reference_mode,
        log,
        em,
    )

    file_list = _collect_file_list(resolved_data_dir, resolved_flag, single_label)

    thinking_step: list = []
    thinking_helpness: list = []
    label: list = []
    kto_tag: list = []

    for file_path in file_list:
        tmp = load_json(file_path)
        thinking_step.extend(tmp[0])
        thinking_helpness.extend(tmp[1])
        label.extend(tmp[2])
        kto_tag.extend(tmp[3])

    pos = {"step": [], "helpness": [], "label": [], "kto": []}
    neg = {"step": [], "helpness": [], "label": [], "kto": []}

    for s, h, lab, k in zip(thinking_step, thinking_helpness, label, kto_tag):
        bucket = pos if lab > label_threshold else neg
        bucket["step"].append(s)
        bucket["helpness"].append(h)
        bucket["label"].append(lab)
        bucket["kto"].append(k)

    logger.info(
        "Loaded %d samples: positive=%d, negative=%d",
        len(thinking_step),
        len(pos["step"]),
        len(neg["step"]),
    )

    positive_space = Space(pos["step"], pos["helpness"], pos["label"], pos["kto"])
    negative_space = Space(neg["step"], neg["helpness"], neg["label"], neg["kto"])
    global_space = Space(thinking_step, thinking_helpness, label, kto_tag)

    return Advantage(
        global_space,
        positive_space,
        negative_space,
        log,
        em,
        reference_mode=reference_mode,
    )
