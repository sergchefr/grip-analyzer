"""Fit one network on a fixed train/validation partition."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from .data import CHANNELS, SCALARS, Preprocessor
from .models import MODELS


@dataclass(frozen=True)
class Config:
    seed: int = 42
    batch_size: int = 512
    max_epochs: int = 60
    patience: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.2
    num_workers: int = 0

    def __post_init__(self):
        if self.batch_size < 2 or min(self.max_epochs, self.patience) < 1:
            raise ValueError("Нужны batch_size ≥ 2, max_epochs и patience ≥ 1")
        if self.num_workers:
            raise ValueError("Индексные батчи из готовых тензоров используют num_workers=0")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def macro_ap(labels, scores, groups):
    return float(np.mean([average_precision_score(labels[idx], scores[idx])
                          if labels[idx].any() else 0.0 for idx in groups]))


def group_indices(meta, indices):
    return list(meta.iloc[indices].groupby("part_id").indices.values())


def tensor_split(arrays, labels, indices, preprocessor):
    inputs, counts = preprocessor.transform(arrays, indices)
    return (*map(torch.from_numpy, inputs), torch.from_numpy(labels[indices])), counts


@torch.inference_mode()
def evaluate(model, tensors, batch_size, device):
    model.eval()
    chunks = []
    for batch in zip(*(tensor.split(batch_size) for tensor in tensors[:3]), strict=True):
        chunks.append(model(*(tensor.to(device) for tensor in batch)))
    logits = torch.cat(chunks)
    loss = nn.functional.binary_cross_entropy_with_logits(logits, tensors[3].to(device))
    return logits.sigmoid().cpu(), loss.item()


def benchmark(model, tensors, device):
    # Same 512 prepared candidates and block size for every fold and network.
    block = tuple(tensor[:512].to(device) for tensor in tensors[:3])
    model.eval()
    with torch.inference_mode():
        for _ in range(5):
            model(*block).sigmoid()
        synchronize(device)
        start = perf_counter()
        for _ in range(20):
            model(*block).sigmoid()
        synchronize(device)
    return len(block[0]), (perf_counter() - start) / 20


def fit(name, arrays, meta, train, validation, config, device, *, epochs, early_stop,
        smoke=False):
    preprocessor = Preprocessor.fit(arrays, train)
    labels = meta.success.to_numpy(dtype=np.float32)
    train_tensors, train_counts = tensor_split(arrays, labels, train, preprocessor)
    val_tensors, val_counts = tensor_split(arrays, labels, validation, preprocessor)
    train_groups = group_indices(meta, train)
    val_groups = group_indices(meta, validation)
    attempts = [(config.batch_size, device)]
    if device.type == "cuda":
        attempts += [(batch, device) for batch in (256, 128) if batch < config.batch_size]
        attempts.append((attempts[-1][0], torch.device("cpu")))
    for batch_size, storage in attempts:
        try:
            result = fit_tensors(name, train_tensors, val_tensors, train_groups, val_groups,
                                 config, device, storage, batch_size, epochs, early_stop, smoke)
            break
        except torch.OutOfMemoryError:
            if storage.type == "cpu" or device.type != "cuda":
                raise
        torch.cuda.empty_cache()
        print(f"{name}: нехватка памяти при batch_size={batch_size}, повтор с меньшей нагрузкой",
              flush=True)
    return result | dict(
        preprocessor=preprocessor.state(), channels=list(CHANNELS), scalars=list(SCALARS),
        lower_normal_y_sign=-1, positions_mm=list(range(-12, 13)), dropout=config.dropout,
        train_missing=train_counts, validation_missing=val_counts,
    )


def fit_tensors(name, train, val, train_groups, val_groups, config, device, storage,
                batch_size, epochs, early_stop, smoke):
    start = perf_counter()
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = MODELS[name](config.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    train_labels, val_labels = train[3].numpy(), val[3].numpy()
    train = tuple(tensor.to(storage) for tensor in train)
    val = tuple(tensor.to(storage) for tensor in val)
    history = []
    best_ap, best_epoch = -np.inf, 0
    for epoch in range(1, epochs + 1):
        epoch_start = perf_counter()
        model.train()
        order = torch.randperm(len(train[3]), device=storage)
        batches = list(order.split(batch_size))
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        for indices in batches[:2] if smoke else batches:
            *inputs, targets = (tensor[indices].to(device) for tensor in train)
            optimizer.zero_grad(set_to_none=True)
            logits = model(*inputs)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
            loss.backward()
            if smoke:
                assert logits.shape == targets.shape and loss.isfinite().item()
                assert any(parameter.grad is not None and parameter.grad.abs().sum().item() > 0
                           for parameter in model.parameters())
            optimizer.step()

        train_scores, train_bce = evaluate(model, train, batch_size, device)
        row = dict(epoch=epoch, train_BCE=train_bce, LR=config.learning_rate,
                   train_AP=macro_ap(train_labels, train_scores.numpy(), train_groups))
        if early_stop:
            scores, val_bce = evaluate(model, val, batch_size, device)
            ap = macro_ap(val_labels, scores.numpy(), val_groups)
            row.update(validation_BCE=val_bce, validation_AP=ap)
        else:
            ap = 0.0
        if not early_stop or ap > best_ap:
            best_ap, best_epoch = ap, epoch
            weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        row["seconds"] = perf_counter() - epoch_start
        history.append(row)
        if early_stop and epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(weights)
    scores, _ = evaluate(model, val, batch_size, device)
    timed_rows, inference_s = (benchmark(model, val, device) if not early_stop
                               else (None, None))
    memory = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    return dict(model=name, weights=weights, scores=scores, history=history,
                best_epoch=best_epoch, batch_size=batch_size, storage=str(storage),
                parameters=sum(parameter.numel() for parameter in model.parameters()),
                memory_mib=memory, fit_s=perf_counter() - start, timed_rows=timed_rows,
                inference_s=inference_s)
