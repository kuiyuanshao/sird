import numpy as np
import torch


def _split_columns(widths, allocation, rng):
    quotas = np.repeat(allocation // widths, widths)
    starts = np.cumsum(widths) - widths
    for start, width, remainder in zip(starts, widths, allocation % widths):
        quotas[start + rng.choice(width, size=remainder, replace=False)] += 1
    return quotas


def select_condition_subnet(model, transformer, condition_groups, *, size, seed, quota=1024):
    named = dict(model.named_parameters())
    names = [
        name for name in named
        if not any(part in name for part in ("norm", ".head.0.", "cfg_mask"))
    ]
    total = sum(named[name].numel() for name in names)
    if not 1 <= size <= total:
        raise ValueError(f"subnet_size must be between 1 and {total}, got {size}.")
    if quota < 0:
        raise ValueError(f"condition_quota must be nonnegative, got {quota}.")

    rng = np.random.default_rng(seed)
    if not condition_groups:
        selected = np.sort(rng.choice(total, size=size, replace=False))
        return (names, torch.from_numpy(selected).long()), []

    weight_name = "model.cond_embed.0.weight"
    height, width = named[weight_name].shape
    if sum(condition_groups.values()) != width:
        raise ValueError("Condition group widths do not match the condition embedding.")

    offset = sum(named[name].numel() for name in names[:names.index(weight_name)])
    weight_indices = np.arange(offset, offset + height * width).reshape(height, width)

    schema = {entry["name"]: entry for entry in transformer.get_sird_schema()}
    columns = []
    start = 0
    for name, group_width in condition_groups.items():
        field = schema[name]
        if field["type"] in ("numeric_aux", "categorical_aux") and name not in {"R", "W"}:
            labels = transformer.generated_columns[field["start_idx"]:field["end_idx"]]
            if len(labels) != group_width:
                raise ValueError(f"Encoded column count does not match the condition group {name}.")
            for column, label in enumerate(labels):
                columns.append((name, label, weight_indices[:, start + column]))
        start += group_width
    if not columns:
        selected = np.sort(rng.choice(total, size=size, replace=False))
        return (names, torch.from_numpy(selected).long()), []
    if quota > size:
        raise ValueError(f"condition_quota ({quota}) exceeds subnet_size ({size}).")

    column_variables = np.array([name for name, _, _ in columns])
    starts = np.flatnonzero(np.r_[True, column_variables[1:] != column_variables[:-1]])
    widths = np.diff(np.r_[starts, len(columns)])
    if quota == 0:
        quotas = np.zeros(len(columns), dtype=int)
    else:
        variable_quota, extra = divmod(quota, len(starts))
        allocation = variable_quota + (np.arange(len(starts)) < extra)
        if np.any(allocation > height * widths):
            raise ValueError("Fixed condition quota exceeds the available weights.")
        quotas = _split_columns(widths, allocation, rng)

    reserved = np.concatenate([
        rng.choice(columns[j][2], size=quotas[j], replace=False)
        for j in np.flatnonzero(quotas)
    ]) if quotas.any() else np.empty(0, dtype=int)
    available = np.ones(total, dtype=bool)
    available[reserved] = False
    uniform = rng.choice(np.flatnonzero(available), size=size - len(reserved), replace=False)
    selected = np.sort(np.concatenate((reserved, uniform)))
    available[uniform] = False
    allocations = [
        {"variable": name, "column": label, "eligible": len(indices),
         "reserved": int(count), "actual": int((~available[indices]).sum())}
        for (name, label, indices), count in zip(columns, quotas)
    ]
    return (names, torch.from_numpy(selected).long()), allocations
