"""Batch collation that pads the variable object dimension N."""

from __future__ import annotations

from typing import Any, Sequence

import torch

from smallgot.interface import FIELDS, META_FIELDS, PER_OBJECT_FIELDS


def collate_samples(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Stack samples into a batch, zero-padding per-object fields to the max N.

    Padding values are 0 / False, so every `*_valid` mask is False on padded
    rows. Metadata fields are gathered into Python lists.
    """
    if not samples:
        raise ValueError("cannot collate an empty list of samples")

    max_n = max(s["obj_feats"].shape[0] for s in samples)
    batch: dict[str, Any] = {}

    for name in FIELDS:
        present = [name in s for s in samples]
        if not any(present):
            continue
        if not all(present):
            raise ValueError(f"field {name} is present in some samples but not all")

        values = [s[name] for s in samples]
        if name in PER_OBJECT_FIELDS:
            padded = []
            for v in values:
                pad_rows = max_n - v.shape[0]
                if pad_rows:
                    pad = v.new_zeros((pad_rows, *v.shape[1:]))
                    v = torch.cat([v, pad], dim=0)
                padded.append(v)
            values = padded
        batch[name] = torch.stack(values, dim=0)

    for name in META_FIELDS:
        if any(name in s for s in samples):
            batch[name] = [s.get(name) for s in samples]

    return batch
