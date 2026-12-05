import csv
import itertools
import json
import logging
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from neuralNetwork import NeuralNetwork


# ===================
# 1. CONFIGURATION
# ==================
@dataclass(frozen=True)
class PipelineConfig:
    train_path: Path = Path("data/raw/train-00000-of-00001.parquet")
    test_path: Path = Path("data/raw/test-00000-of-00001.parquet")
    artifact_dir: Path = Path("artifacts")

    seed: int = 42
    val_size: float = 0.15

    pad_token: str = "<PAD>"
    unk_token: str = "<UNK>"
    pad_idx: int = 0
    unk_idx: int = 1
    max_vocab_size: int = 10000
    max_seq_len: int = 64
    token_pattern: re.Pattern = field(default_factory=lambda: re.compile(r"\b\w+\b"))

    max_epochs: int = 40
    patience: int = 5
    eval_batch_size: int = 64


# ==============================
# 2. LOGGING & REPRODUCIBILITY
# ==============================
def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("text_classifier")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================================
# 3. DATA LOADING & PREPROCESSING
# ==================================
def load_and_split_data(cfg: PipelineConfig, logger: logging.Logger):
    train_df = pd.read_parquet(cfg.train_path)
    test_df = pd.read_parquet(cfg.test_path)

    y_train_full = train_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()
    class_names = [str(i) for i in range(int(y_train_full.max()) + 1)]

    X_train, X_val, y_train, y_val = train_test_split(
        train_df["text"].tolist(),
        y_train_full,
        test_size=cfg.val_size,
        random_state=cfg.seed,
        stratify=y_train_full,
    )

    X_test = test_df["text"].tolist()

    logger.info(f"Split sizes -> Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    logger.info(f"Number of classes: {len(class_names)}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names


def tokenize(text: str, pattern: re.Pattern) -> list[str]:
    return pattern.findall(text.lower())


def build_vocab(texts: list[str], cfg: PipelineConfig) -> dict[str, int]:
    counts = Counter(tok for text in texts for tok in tokenize(text, cfg.token_pattern))
    vocab = {cfg.pad_token: cfg.pad_idx, cfg.unk_token: cfg.unk_idx}
    vocab.update({
        word: idx
        for idx, (word, _) in enumerate(counts.most_common(cfg.max_vocab_size - 2), start=2)
    })
    return vocab


def encode_and_pad(texts: list[str], vocab: dict[str, int], cfg: PipelineConfig) -> np.ndarray:
    encoded = np.full((len(texts), cfg.max_seq_len), fill_value=cfg.pad_idx, dtype=np.int64)
    for i, text in enumerate(texts):
        ids = [vocab.get(tok, cfg.unk_idx) for tok in tokenize(text, cfg.token_pattern)[:cfg.max_seq_len]]
        encoded[i, :len(ids)] = ids
    return encoded


def create_tensor_dataset(
    texts: list[str], labels: np.ndarray, vocab: dict[str, int], cfg: PipelineConfig
) -> TensorDataset:
    input_ids = encode_and_pad(texts, vocab, cfg)
    return TensorDataset(
        torch.from_numpy(input_ids).long(),
        torch.from_numpy(labels).long(),
    )


def prepare_datasets(
    train_split: tuple[list[str], np.ndarray],
    val_split: tuple[list[str], np.ndarray],
    test_split: tuple[list[str], np.ndarray],
    cfg: PipelineConfig,
    logger: logging.Logger,
) -> tuple[TensorDataset, TensorDataset, TensorDataset, dict[str, int]]:
    vocab = build_vocab(train_split[0], cfg)
    logger.info(f"Vocabulary size: {len(vocab)}")

    train_ds = create_tensor_dataset(*train_split, vocab, cfg)
    val_ds = create_tensor_dataset(*val_split, vocab, cfg)
    test_ds = create_tensor_dataset(*test_split, vocab, cfg)
    return train_ds, val_ds, test_ds, vocab


# ==========================================
# 4. TRAINING & EVALUATION
# ==========================================
def evaluate_loader(
    model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module | None = None
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    preds, labels = [], []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs = model(batch_x)
            if criterion is not None:
                total_loss += criterion(outputs, batch_y).item()
            preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            labels.extend(batch_y.cpu().numpy())

    avg_loss = total_loss / len(loader) if criterion is not None else 0.0
    return avg_loss, np.array(preds), np.array(labels)


def run_experiment(
    params: dict,
    train_dataset: TensorDataset,
    val_dataset: TensorDataset,
    vocab_size: int,
    n_classes: int,
    device: torch.device,
    cfg: PipelineConfig,
) -> dict:
    seed_everything(cfg.seed)

    train_loader = DataLoader(train_dataset, batch_size=params["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.eval_batch_size, shuffle=False)

    model = NeuralNetwork(
        vocab_size=vocab_size,
        embed_dim=params["embed_dim"],
        n_classes=n_classes,
        hidden_layer=params["hidden_layer"],
        activation_layer=params["activation_layer"],
        dropout=params["dropout"],
        use_batchnorm=params["use_batchnorm"],
        pad_idx=cfg.pad_idx,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_state_dict = None
    epochs_without_improvement = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        val_loss, val_preds, val_labels = evaluate_loader(model, val_loader, device, criterion)
        val_acc = accuracy_score(val_labels, val_preds)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.patience:
                break

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "state_dict": best_state_dict,
    }


def run_grid_search(
    param_grid: dict,
    train_dataset: TensorDataset,
    val_dataset: TensorDataset,
    vocab_size: int,
    class_names: list[str],
    device: torch.device,
    paths: dict[str, Path],
    cfg: PipelineConfig,
    logger: logging.Logger,
) -> None:
    csv_headers = [
        "run_id", "embed_dim", "hidden_layer", "activation_layer",
        "dropout", "use_batchnorm", "lr", "batch_size",
        "stopped_best_epoch", "best_val_loss", "best_val_acc",
    ]

    keys = list(param_grid.keys())
    combinations = list(itertools.product(*param_grid.values()))
    overall_best_val_acc = -1.0
    overall_best_config = None

    logger.info(f"Starting Grid Search ({len(combinations)} combinations)...")

    with paths["grid_csv"].open(mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)

        for run_id, values in enumerate(combinations, start=1):
            params = dict(zip(keys, values))
            logger.info(f"Run [{run_id}/{len(combinations)}] Params: {params}")

            result = run_experiment(
                params, train_dataset, val_dataset, vocab_size, len(class_names), device, cfg
            )
            val_loss = result["best_val_loss"]
            val_acc = result["best_val_acc"]
            best_ep = result["best_epoch"]

            logger.info(f"  -> Best Epoch: {best_ep} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100:.2f}%")

            writer.writerow([
                run_id,
                params["embed_dim"],
                str(params["hidden_layer"]),
                str(params["activation_layer"]),
                params["dropout"],
                params["use_batchnorm"],
                params["lr"],
                params["batch_size"],
                best_ep,
                round(val_loss, 4),
                round(val_acc, 4),
            ])
            f.flush()

            if val_acc > overall_best_val_acc:
                overall_best_val_acc = val_acc
                overall_best_config = params
                torch.save({
                    "model_state_dict": result["state_dict"],
                    "vocab_size": vocab_size,
                    "embed_dim": params["embed_dim"],
                    "n_classes": len(class_names),
                    "hidden_layer": params["hidden_layer"],
                    "activation_layer": params["activation_layer"],
                    "dropout": params["dropout"],
                    "use_batchnorm": params["use_batchnorm"],
                    "pad_idx": cfg.pad_idx,
                    "max_seq_len": cfg.max_seq_len,
                    "class_names": class_names,
                }, paths["best_model"])
                logger.info("  *** New overall best model saved! ***")

    logger.info(f"Grid search complete! Results logged to: {paths['grid_csv']}")
    logger.info(f"Winning Hyperparameters: {overall_best_config} (Val Acc: {overall_best_val_acc * 100:.2f}%)")


def evaluate_best_model(
    test_dataset: TensorDataset,
    device: torch.device,
    model_path: Path,
    cfg: PipelineConfig,
    logger: logging.Logger,
) -> None:
    logger.info("Evaluating winning model on unseen Test set...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)

    best_model = NeuralNetwork(
        vocab_size=checkpoint["vocab_size"],
        embed_dim=checkpoint["embed_dim"],
        n_classes=checkpoint["n_classes"],
        hidden_layer=checkpoint["hidden_layer"],
        activation_layer=checkpoint["activation_layer"],
        dropout=checkpoint["dropout"],
        use_batchnorm=checkpoint["use_batchnorm"],
        pad_idx=checkpoint["pad_idx"],
    ).to(device)
    best_model.load_state_dict(checkpoint["model_state_dict"])

    test_loader = DataLoader(test_dataset, batch_size=cfg.eval_batch_size, shuffle=False)
    _, test_preds, test_labels = evaluate_loader(best_model, test_loader, device)

    test_acc = accuracy_score(test_labels, test_preds)
    report = classification_report(test_labels, test_preds, target_names=[str(c) for c in checkpoint["class_names"]])

    logger.info(f"Final Unseen Test Accuracy (Winning Model): {test_acc * 100:.2f}%")
    logger.info(f"Classification Report:\n{report}")


# ================
# MAIN
# ================
def main() -> None:
    cfg = PipelineConfig()
    cfg.artifact_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "log": cfg.artifact_dir / "training.log",
        "vocab": cfg.artifact_dir / "vocab.json",
        "grid_csv": cfg.artifact_dir / "grid_results.csv",
        "best_model": cfg.artifact_dir / "best_overall_model.pt",
    }

    logger = setup_logging(paths["log"])
    seed_everything(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    train_split, val_split, test_split, class_names = load_and_split_data(cfg, logger)
    train_dataset, val_dataset, test_dataset, vocab = prepare_datasets(
        train_split, val_split, test_split, cfg, logger
    )
    paths["vocab"].write_text(json.dumps(vocab, indent=2), encoding="utf-8")

    param_grid = {
        "embed_dim": [128],
        "hidden_layer": [(128, 64), (256, 128)],
        "activation_layer": [("relu", "relu"), ("gelu", "gelu")],
        "dropout": [0.2, 0.4],
        "use_batchnorm": [True, False],
        "lr": [1e-3],
        "batch_size": [32],
    }

    run_grid_search(
        param_grid=param_grid,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        vocab_size=len(vocab),
        class_names=class_names,
        device=device,
        paths=paths,
        cfg=cfg,
        logger=logger,
    )

    evaluate_best_model(
        test_dataset=test_dataset,
        device=device,
        model_path=paths["best_model"],
        cfg=cfg,
        logger=logger,
    )


if __name__ == "__main__":
    main()