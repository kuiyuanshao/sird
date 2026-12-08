import numpy as np
import torch


def select_categorical_subnet(model, transformer, condition_groups, *, size, quota, seed):
    named = dict(model.named_parameters())
    names = [
        name for name in named
        if not any(part in name for part in ("norm", ".head.0.", "cfg_mask"))
    ]
    total = sum(named[name].numel() for name in names)
    if not 1 <= size <= total:
        raise ValueError(f"subnet_size must be between 1 and {total}, got {size}.")
    if quota < 0:
        raise ValueError(f"categorical_quota must be nonnegative, got {quota}.")

    rng = np.random.default_rng(seed)
    if quota == 0 or not condition_groups:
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
        if field["type"] == "categorical_aux" and name not in {"R", "W"}:
            labels = transformer.generated_columns[field["start_idx"]:field["end_idx"]]
            if len(labels) != group_width:
                raise ValueError(f"One-hot column count does not match the condition group {name}.")
            for column, label in enumerate(labels):
                columns.append((name, label, weight_indices[:, start + column]))
        start += group_width
    if not columns:
        selected = np.sort(rng.choice(total, size=size, replace=False))
        return (names, torch.from_numpy(selected).long()), []
    if quota > size:
        raise ValueError(f"categorical_quota ({quota}) exceeds subnet_size ({size}).")

    variables = list(dict.fromkeys(name for name, _, _ in columns))
    variable_quota, extra = divmod(quota, len(variables))
    quotas = np.zeros(len(columns), dtype=int)
    for i, name in enumerate(variables):
        positions = np.array([j for j, (variable, _, _) in enumerate(columns) if variable == name])
        allocation = variable_quota + (i < extra)
        base, remainder = divmod(allocation, len(positions))
        if base < 1 or base + bool(remainder) > height:
            raise ValueError(
                f"{name} received a quota of {allocation} for {len(positions)} one-hot columns. "
                f"The quota must be between {len(positions)} and {height * len(positions)}."
            )
        quotas[positions] = base
        quotas[rng.choice(positions, size=remainder, replace=False)] += 1

    reserved = np.concatenate([
        rng.choice(indices, size=count, replace=False)
        for (_, _, indices), count in zip(columns, quotas)
    ])
    available = np.ones(total, dtype=bool)
    available[reserved] = False
    uniform = rng.choice(np.flatnonzero(available), size=size - len(reserved), replace=False)
    selected = np.sort(np.concatenate((reserved, uniform)))
    allocations = [
        {"variable": name, "one_hot_column": label, "eligible": len(indices),
         "reserved": int(count), "actual": int(np.isin(indices, selected).sum())}
        for (name, label, indices), count in zip(columns, quotas)
    ]
    return (names, torch.from_numpy(selected).long()), allocations
