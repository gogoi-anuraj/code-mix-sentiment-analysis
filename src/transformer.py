"""Fine-tuning a pretrained transformer (MuRIL) for 3-class sentiment.

What fine-tuning means: MuRIL already learned language from a huge corpus of
Indian-language text (pretraining). We add a small classification layer on
top and train ALL weights a little on our 14k tweets, with a small learning
rate so the pretrained knowledge is adjusted, not overwritten.

The loop mirrors src/train.py (early stopping on validation Macro-F1, best
epoch restored), plus the standard transformer recipe:
    AdamW            Adam with decoupled weight decay (not on biases/LayerNorm)
    linear warmup    learning rate rises over the first warmup_ratio of steps,
                     then decays linearly to 0; avoids early large updates
    fp16 autocast    16-bit maths where safe: about 2x faster on a T4
    GradScaler       scales the loss so tiny fp16 gradients do not round to 0
    grad clipping    caps the gradient norm, as for the LSTMs

Subword tokenization: the tokenizer splits words into pieces from a fixed
vocabulary ("bakwas" -> "bak", "##was"), so there are no unknown words in
the LSTM sense: any spelling can be built from pieces.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset


def load_pretrained(model_name: str, num_labels: int, labels: list[str]):
    """Tokenizer + sequence classifier with a fresh classification head."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels,
        id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)},
    )
    return tok, model


class EncodedDataset(Dataset):
    """Texts tokenized once up front (no padding yet); labels as class indices."""

    def __init__(self, texts, labels, tokenizer, label_names: list[str], max_len: int = 128):
        enc = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        index = {l: i for i, l in enumerate(label_names)}
        self.labels = [index[l] for l in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"input_ids": self.input_ids[i], "attention_mask": self.attention_mask[i], "labels": self.labels[i]}


def make_text_loaders(frames: dict, text_col: str, tokenizer, label_names: list[str], max_len: int,
                      batch_size: int, seed: int) -> dict:
    from transformers import DataCollatorWithPadding

    collator = DataCollatorWithPadding(tokenizer)
    loaders = {}
    for split, df in frames.items():
        ds = EncodedDataset(df[text_col], df["label"], tokenizer, label_names, max_len)
        g = torch.Generator().manual_seed(seed)
        loaders[split] = DataLoader(ds, batch_size=batch_size if split == "train" else batch_size * 2,
                                    shuffle=(split == "train"), generator=g, collate_fn=collator)
    return loaders


def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def predict_logits(model, loader, device, fp16: bool = False) -> tuple[np.ndarray, float]:
    """Logits [N, C] in loader order, and the mean cross-entropy loss."""
    model.eval()
    out, loss_sum, n = [], 0.0, 0
    use_amp = fp16 and device.type == "cuda"
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            res = model(**batch)
        loss_sum += res.loss.float().item() * len(batch["labels"])
        n += len(batch["labels"])
        out.append(res.logits.float().cpu().numpy())
    return np.concatenate(out), loss_sum / max(1, n)


def train_transformer(model, loaders: dict, device, *, epochs: int = 4, lr: float = 2e-5,
                      weight_decay: float = 0.01, warmup_ratio: float = 0.1, fp16: bool = True,
                      grad_clip: float = 1.0, patience: int = 2, verbose: bool = True):
    """Fine-tune with early stopping on validation Macro-F1. Returns (best model, history)."""
    from transformers import get_linear_schedule_with_warmup

    model.to(device)
    use_amp = fp16 and device.type == "cuda"
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=lr)
    total_steps = epochs * len(loaders["train"])
    sched = get_linear_schedule_with_warmup(opt, int(warmup_ratio * total_steps), total_steps)
    scaler = _grad_scaler(use_amp)
    y_val = np.array(loaders["val"].dataset.labels)

    best_f1, best_state, best_epoch, waited, history = -1.0, None, 0, 0, []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for batch in loaders["train"]:
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.float().item() * len(batch["labels"])
            n += len(batch["labels"])

        logits, val_loss = predict_logits(model, loaders["val"], device, fp16)
        f1 = f1_score(y_val, logits.argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, "val_macro_f1": f1,
                        "seconds": time.time() - t0})
        improved = f1 > best_f1
        if improved:
            best_f1, best_epoch, waited = f1, epoch, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            waited += 1
        if verbose:
            print(f"  epoch {epoch}  train loss {total / n:.3f}  val loss {val_loss:.3f}  "
                  f"val Macro-F1 {f1 * 100:5.2f}  ({time.time() - t0:.0f}s){' *' if improved else ''}")
        if waited >= patience:
            if verbose:
                print(f"  early stop; best epoch {best_epoch}")
            break

    model.load_state_dict(best_state)
    return model, history


def tokenizer_stats(tokenizer, texts, max_len: int) -> dict:
    """Subword length distribution and how often the tokenizer falls back to [UNK]."""
    enc = tokenizer(list(texts), truncation=False, add_special_tokens=True)
    lengths = np.array([len(ids) for ids in enc["input_ids"]])
    unk = tokenizer.unk_token_id
    n_unk = sum(ids.count(unk) for ids in enc["input_ids"]) if unk is not None else 0
    n_tok = int(lengths.sum())
    return {"p50": float(np.percentile(lengths, 50)), "p95": float(np.percentile(lengths, 95)),
            "p99": float(np.percentile(lengths, 99)), "max": int(lengths.max()),
            "share_over_max_len": float((lengths > max_len).mean()), "unk_rate": n_unk / max(1, n_tok)}


def ensure_muril(cfg: dict, data: dict | None = None, device=None, verbose: bool = True, load_fn=None):
    """The Approach A MuRIL from Part 7: local copy, then the Hub, then retrain one seed.

    Returns (tokenizer, model, source). Order:
      1. models/muril/best (if this session already has it)
      2. transformer.hub_repo on the Hugging Face Hub (private repos need the HF_TOKEN secret)
      3. fine-tune one seed now (about 10 minutes on a T4) and save it to models/muril/best
    """
    import json
    from pathlib import Path

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from src.utils import get_device, hf_token, set_seed

    t, labels = cfg["transformer"], cfg["data"]["labels"]
    best_dir = Path(cfg["paths"]["models_dir"]) / "muril" / "best"
    if (best_dir / "config.json").exists():
        return AutoTokenizer.from_pretrained(best_dir), AutoModelForSequenceClassification.from_pretrained(best_dir), str(best_dir)
    if t.get("hub_repo"):
        try:
            token = hf_token()
            tok = AutoTokenizer.from_pretrained(t["hub_repo"], token=token)
            model = AutoModelForSequenceClassification.from_pretrained(t["hub_repo"], token=token)
            return tok, model, f"hub:{t['hub_repo']}"
        except Exception as e:
            if verbose:
                print("Could not load", t["hub_repo"], "->", type(e).__name__, str(e)[:160])
    if verbose:
        print("No saved MuRIL found: fine-tuning one seed now (Approach A).")
    if data is None:
        from src.preprocessing import ensure_clean

        data = ensure_clean(cfg, verbose=verbose)
    device = device or get_device()
    seed = t.get("retrain_seed", 44)
    set_seed(seed)
    tok, model = (load_fn or load_pretrained)(t["model_name"], len(labels), labels)
    loaders = make_text_loaders({s: data[s] for s in ("train", "val")}, t["input_col"], tok, labels,
                                t["max_len"], t["batch_size"], seed)
    model, hist = train_transformer(model, loaders, device, epochs=t["epochs"], lr=t["lr"],
                                    weight_decay=t["weight_decay"], warmup_ratio=t["warmup_ratio"], fp16=t["fp16"],
                                    grad_clip=t["grad_clip"], patience=t["patience"], verbose=verbose)
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir)
    tok.save_pretrained(best_dir)
    (best_dir / "run_info.json").write_text(json.dumps({"seed": seed, "labels": labels, "input_col": t["input_col"],
                                                       "retrained_in": "ensure_muril"}, indent=2), encoding="utf-8")
    return tok, model.cpu(), "retrained (seed %d)" % seed
