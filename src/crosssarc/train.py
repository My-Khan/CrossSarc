"""Training loop for CrossSarc, extracted from the original Kaggle/Colab notebooks.

Discriminative learning rates, cosine schedule with linear warmup, gradient accumulation,
FP16, gradient clipping (max norm 1.0), linear warmup of the auxiliary losses, and early
stopping on validation F1 with restoration of the best checkpoint.
"""
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

from .data import CrossSarcDataset
from .metrics import compute_all_metrics
from .model import CrossSarcModel, total_loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model, encoder_lr, head_lr, weight_decay):
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    groups = {"enc_decay": [], "enc_nodecay": [], "head_decay": [], "head_nodecay": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        enc = name.startswith(("urdu_encoder", "roman_encoder"))
        nd = any(k in name for k in no_decay)
        groups[("enc" if enc else "head") + ("_nodecay" if nd else "_decay")].append(p)
    return torch.optim.AdamW([
        {"params": groups["enc_decay"], "weight_decay": weight_decay, "lr": encoder_lr},
        {"params": groups["enc_nodecay"], "weight_decay": 0.0, "lr": encoder_lr},
        {"params": groups["head_decay"], "weight_decay": weight_decay, "lr": head_lr},
        {"params": groups["head_nodecay"], "weight_decay": 0.0, "lr": head_lr},
    ])


def _forward(model, batch, cfg, aux_scale, use_amp):
    with torch.autocast(device_type="cuda", enabled=use_amp):
        logits, pu, pr = model(batch["urdu_input_ids"], batch["urdu_attention_mask"],
                               batch["roman_input_ids"], batch["roman_attention_mask"])
        loss, comp = total_loss(logits, pu, pr, batch["labels"], cfg, aux_scale)
    return logits, loss, comp


@torch.no_grad()
def evaluate(model, loader, cfg, device, use_amp):
    model.eval()
    probs, preds, trues, loss_sum = [], [], [], 0.0
    for batch in tqdm(loader, desc="Evaluating", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        logits, loss, _ = _forward(model, batch, cfg, 1.0, use_amp)
        loss_sum += loss.item() * batch["labels"].size(0)
        probs.extend(torch.softmax(logits.float(), 1)[:, 1].cpu().numpy())
        preds.extend(logits.float().argmax(1).cpu().numpy())
        trues.extend(batch["labels"].cpu().numpy())
    return loss_sum / len(trues), compute_all_metrics(trues, preds, probs), np.array(trues), np.array(preds), np.array(probs)


def train_crosssarc(train_df, val_df, test_df, cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.fp16 and device.type == "cuda"
    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(os.path.join(cfg.output_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    set_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.encoder_name)
    mk = lambda d, shuffle: DataLoader(
        CrossSarcDataset(d["urdu_text"], d["roman_urdu_translation"], d["is_sarcastic"], tok, cfg.max_len),
        batch_size=cfg.batch_size, shuffle=shuffle)
    train_loader, val_loader, test_loader = mk(train_df, True), mk(val_df, False), mk(test_df, False)

    model = CrossSarcModel(cfg.encoder_name, cfg.proj_dim, dropout=cfg.dropout,
                           num_heads=cfg.num_attention_heads).to(device)
    optimizer = build_optimizer(model, cfg.lr, cfg.head_lr, cfg.weight_decay)
    total_steps = max(1, len(train_loader) // cfg.grad_accum_steps) * cfg.epochs
    sched_fn = get_cosine_schedule_with_warmup if cfg.scheduler == "cosine" else get_linear_schedule_with_warmup
    scheduler = sched_fn(optimizer, max(1, int(cfg.warmup_frac * total_steps)), total_steps)
    aux_warmup_steps = max(1, int(cfg.aux_loss_warmup_frac * total_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_path = os.path.join(cfg.output_dir, "best_model.pt")
    best_f1, patience, history, opt_steps = -1.0, 0, [], 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        sums = {"loss": 0.0, "ce": 0.0, "contrastive": 0.0, "consistency": 0.0}
        n_seen = 0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}")
        for step, batch in enumerate(pbar):
            batch = {k: v.to(device) for k, v in batch.items()}
            aux_scale = min(1.0, opt_steps / aux_warmup_steps)
            _, loss, comp = _forward(model, batch, cfg, aux_scale, use_amp)
            scaler.scale(loss / cfg.grad_accum_steps).backward()
            bs = batch["labels"].size(0)
            n_seen += bs
            sums["loss"] += loss.item() * bs
            for k in ("ce", "contrastive", "consistency"):
                sums[k] += comp[k] * bs
            pbar.set_postfix(loss=f"{loss.item():.4f}", aux_scale=f"{aux_scale:.2f}")
            if (step + 1) % cfg.grad_accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                opt_steps += 1

        val_loss, val_m, *_ = evaluate(model, val_loader, cfg, device, use_amp)
        row = {"epoch": epoch, "loss": sums["loss"] / n_seen, "eval_loss": val_loss,
               **{f"train_{k}": sums[k] / n_seen for k in ("ce", "contrastive", "consistency")},
               **{f"eval_{k}": v for k, v in val_m.items()}}
        history.append(row)
        print(f"[CrossSarc] epoch {epoch} train_loss={row['loss']:.4f} val_loss={val_loss:.4f} val_f1={val_m['f1']:.4f}")
        if val_m["f1"] > best_f1:
            best_f1, patience = val_m["f1"], 0
            torch.save(model.state_dict(), best_path)
        else:
            patience += 1
            if patience >= cfg.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    pd.DataFrame(history).to_csv(os.path.join(cfg.output_dir, "history.csv"), index=False)
    model.load_state_dict(torch.load(best_path, map_location=device))
    _, test_m, y_true, y_pred, y_prob = evaluate(model, test_loader, cfg, device, use_amp)
    row = {"model": "CrossSarc", "experiment": "E6", "seed": cfg.seed, **test_m}
    pd.DataFrame([row]).to_csv(os.path.join(cfg.output_dir, "metrics.csv"), index=False)
    pd.DataFrame({"true_label": y_true, "predicted_label": y_pred, "probability": y_prob}).to_csv(
        os.path.join(cfg.output_dir, "predictions.csv"), index=False)
    return row
