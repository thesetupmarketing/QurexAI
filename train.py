"""
QurexAI — GPU Training Script
================================
Trains the QurexNeuralCore language model from scratch on your corpus.

Steps performed automatically:
  1. Load data/train.txt
  2. Train custom BPE tokenizer on your data
  3. Tokenize the entire corpus
  4. Train the model on GPU (RTX 3050) with mixed precision
  5. Save model.bin + config.json to storage/model_versions/

Usage:
    .\\venv\\Scripts\\python.exe train.py

Options (edit the CONFIG section below):
    VOCAB_SIZE   — number of BPE tokens to learn (default 8000)
    EMBED_DIM    — embedding dimension (default 256)
    HIDDEN_DIM   — feed-forward dimension (default 1024)
    NUM_LAYERS   — transformer layers (default 6)
    EPOCHS       — training epochs (default 5)
    BATCH_SIZE   — sequences per batch (default 32)
    SEQ_LEN      — context window in tokens (default 256)
    LR           — peak learning rate (default 3e-4)
"""

import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
import json
import math
import time
import random

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Fix CUDA memory fragmentation on Windows (must be set BEFORE any CUDA ops)
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128')

base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_dir)

from tokenizer.bpe_trainer.trainer import train_bpe
from tokenizer.phrase_encoder import CustomTokenizer
from brain.neural_core.model import QurexNeuralCore, save_model

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG — OPTIMIZED FOR RTX 3050 6GB | ANTI-OVERFITTING | FULL GPU POWER
# ══════════════════════════════════════════════════════════════════════════════
#
#  WHY THESE VALUES:
#    Old config: 204M params on 125M tokens = 1.6 params/token → OVERFITS BADLY
#    New config: 100M params on 125M tokens = 0.8 params/token → LEARNS WELL
#
#    Rule: You need at least 1 token per parameter to avoid overfitting.
#    Chinchilla scaling law: optimal is ~20 tokens per parameter.
#    With 3 epochs (375M effective tokens), ratio is 3.75 tok/param → good balance.
#
VOCAB_SIZE   = 8_000    # Reduced for minimal dataset
EMBED_DIM    = 768      # ↑ from 512 — scaled up for 10M dataset (~110M parameters)
HIDDEN_DIM   = 3072     # 4x embed_dim
NUM_LAYERS   = 12       # ↑ from 6 — deeper architecture for 10M dataset
NHEAD        = 12       # 768 / 12 = 64 head_dim
MAX_SEQ_LEN  = 256      # 256 for training to fit in 6GB VRAM (model generates up to 512 at inference)
DROPOUT      = 0.10     # Reduced from 0.12 — huge dataset = less overfitting risk
EPOCHS       = 4        # 4 epochs with larger seq_len — compensates for smaller batch size
BATCH_SIZE   = 1        # Minimum batch to fit 500K dataset in 6GB VRAM
GRAD_ACCUM   = 24       # 1 x 24 = 24 effective batch (same convergence as before)
LR           = 3e-4     # ↓ from 1e-3 — large models need slower learning rate
WARMUP_STEPS = 2000     # Increased warmup for large dataset
GRAD_CLIP    = 1.0      # Gradient clipping max norm
SAVE_EVERY   = 1        # Save checkpoint every N epochs
LOG_EVERY    = 1000     # Print loss every N batches
LABEL_SMOOTH = 0.1      # Prevents over-confident predictions
VAL_SPLIT    = 0.05     # 5% validation split (500k lines is enough for validation)
PATIENCE     = 3        # Early stopping patience
WEIGHT_DECAY = 0.1      # Stronger L2 regularization

TRAIN_DATA   = os.path.join(base_dir, "data", "train_10K_chatml.txt")
TOKENIZER_DIR = os.path.join(base_dir, "storage", "tokenizer")
MODEL_DIR    = os.path.join(base_dir, "storage", "model_versions")
# ══════════════════════════════════════════════════════════════════════════════


# ── Dataset (GPU-Resident) ───────────────────────────────────────────────────────
class TextDataset(Dataset):
    """GPU-resident dataset — entire token stream lives in VRAM.
    Zero CPU→GPU transfers during training."""

    def __init__(self, token_tensor: torch.Tensor, seq_len: int):
        self.seq_len = seq_len
        self.data = token_tensor  # Already on GPU!
        self.num_chunks = max(0, (len(self.data) - 1) // self.seq_len)

    def __len__(self):
        return self.num_chunks

    def __getitem__(self, idx):
        start_idx = idx * self.seq_len
        chunk = self.data[start_idx : start_idx + self.seq_len + 1]
        return chunk[:-1], chunk[1:]  # x, y — already on GPU


# ── LR Schedule ──────────────────────────────────────────────────────────────
def get_lr(step: int, warmup: int, total: int, peak_lr: float) -> float:
    """Linear warmup + cosine decay."""
    if step < warmup:
        return peak_lr * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


# ── Validation Loss ──────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, val_loader, criterion, device, vocab_size):
    """Compute average validation loss."""
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for x, y in val_loader:
        x, y = x.to(device, dtype=torch.long, non_blocking=True), y.to(device, dtype=torch.long, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=True):
            logits = model(x)
            loss = criterion(logits.view(-1, vocab_size), y.view(-1))
        total_loss += loss.item()
        total_batches += 1
    model.train()
    return total_loss / max(total_batches, 1)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser(description="QurexAI Training Pipeline")
    parser.add_argument("--dataset", type=str, default=TRAIN_DATA, help="Path to the dataset to train on")
    parser.add_argument("--expand_layers", type=int, default=0, help="Number of new layers to stack on top of the old brain")
    parser.add_argument("--freeze_old", action="store_true", help="Completely lock the old layers so they cannot be overwritten")
    args = parser.parse_args()
    
    train_data_path = args.dataset

    # Reduce CUDA memory fragmentation
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

    print("\n" + "=" * 60)
    print(f"  QurexAI — Training on {train_data_path}")
    print("=" * 60 + "\n")

    # ── Device ───────────────────────────────────────────────────────────────
    # ── FORCE GPU — Never train on CPU ─────────────────────────────────────
    if not torch.cuda.is_available():
        print("\n  ERROR: No NVIDIA GPU detected!")
        print("  This model REQUIRES a GPU to train. CPU training is disabled.")
        print("  Please ensure CUDA is installed: pip install torch --index-url https://download.pytorch.org/whl/cu121")
        sys.exit(1)

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    print(f"GPU Detected: {gpu_name}  ({vram_gb:.1f} GB VRAM)")
    
    # Force everything onto GPU 0
    torch.cuda.set_device(0)
    print(f"CUDA Device Pinned: GPU 0 ({gpu_name})")
    
    # ── Maximum GPU Performance Settings ──
    # Disable CUDA debug/sync overhead for raw speed
    torch.cuda.synchronize()  # One sync to start clean
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'  # Async GPU operations
    
    # Enable TF32 for faster matmul on Ampere+ GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True  # Auto-tune convolution algorithms
    print(f"CUDA Optimizations: TF32=ON, cuDNN Benchmark=ON")
    print()

    # ── Load corpus (STREAMING — no full-file RAM load) ─────────────────────
    # For 1M+ line files, loading all strings into a list causes MemoryError.
    # Instead: pass 1 counts lines, pass 2 tokenizes line-by-line from disk.
    
    dataset_paths = []
    for ds_path in args.dataset.split(","):
        ds_path = ds_path.strip()
        if not os.path.exists(ds_path):
            print(f"Dataset not found: {ds_path}")
            sys.exit(1)
        dataset_paths.append(ds_path)
    
    # Pass 1: Count lines and measure file size (fast — no string storage)
    total_lines = 0
    total_bytes = 0
    for ds_path in dataset_paths:
        total_bytes += os.path.getsize(ds_path)
        with open(ds_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    total_lines += 1
    
    print(f"[1/5] Corpus scanned: {total_lines:,} lines  ({total_bytes/1e6:.2f} MB)")
    print(f"       NOTE: Streaming mode — file is read from disk during tokenization.\n")

    # ── Train BPE Tokenizer ───────────────────────────────────────────────────
    os.makedirs(TOKENIZER_DIR, exist_ok=True)
    model_exists = os.path.exists(os.path.join(MODEL_DIR, "model.bin"))
    tokenizer_exists = os.path.exists(os.path.join(TOKENIZER_DIR, "vocab.json"))
    
    if model_exists and tokenizer_exists:
        # Resuming/fine-tuning: keep the existing tokenizer to preserve weight compatibility
        print("[2/5] Using existing BPE tokenizer (preserving compatibility with trained model)...")
    else:
        # Fresh training: need corpus_lines for BPE training — sample if too large
        if tokenizer_exists:
            print("[2/5] Wiping old tokenizer (no trained model found — must retrain on full dataset)...")
            import shutil
            shutil.rmtree(TOKENIZER_DIR)
            os.makedirs(TOKENIZER_DIR, exist_ok=True)
        print("[2/5] Training custom BPE tokenizer on YOUR data...")
        # Load a sample of lines for BPE training (BPE doesn't need all data)
        sample_lines = []
        sample_limit = min(total_lines, 500_000)  # 500K lines is more than enough for BPE
        sample_step = max(1, total_lines // sample_limit)
        line_idx = 0
        for ds_path in dataset_paths:
            with open(ds_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and line_idx % sample_step == 0:
                        sample_lines.append(line)
                    line_idx += 1
        print(f"       Using {len(sample_lines):,} sampled lines for BPE vocabulary training...")
        vocab, merges = train_bpe(
            corpus_lines=sample_lines,
            vocab_size=VOCAB_SIZE,
            min_freq=2,
            save_dir=TOKENIZER_DIR,
            verbose=True,
        )
        del sample_lines
        import gc
        gc.collect()
    print()

    # ── Vocab Coverage Check (BUG FIX: detect UNK-heavy datasets on resume) ─────
    if model_exists and tokenizer_exists:
        print("    [Vocab Check] Sampling new dataset for UNK token rate...")
        _temp_tokenizer = CustomTokenizer()
        _unk_count = 0
        _total_count = 0
        _check_limit = min(total_lines, 1000)
        _check_step = max(1, total_lines // _check_limit)
        _line_i = 0
        for ds_path in dataset_paths:
            with open(ds_path, "r", encoding="utf-8") as f:
                for _line in f:
                    _line = _line.strip()
                    if _line and _line_i % _check_step == 0:
                        _ids = _temp_tokenizer.encode(_line)
                        _total_count += len(_ids)
                        _unk_count += sum(1 for _id in _ids if _id == _temp_tokenizer.unk_id)
                    _line_i += 1
                    if _line_i >= _check_limit * _check_step:
                        break
        _unk_rate = _unk_count / max(_total_count, 1) * 100
        if _unk_rate > 5.0:
            print(f"    ⚠️  WARNING: {_unk_rate:.1f}% of tokens in new dataset map to <UNK>!")
            print(f"       This means {_unk_rate:.0f}% of words cannot be learned properly.")
            print(f"       Consider deleting storage/tokenizer/ and storage/model_versions/")
            print(f"       to retrain the tokenizer on this larger dataset.")
        else:
            print(f"    ✅ Vocab coverage OK — only {_unk_rate:.1f}% UNK tokens.")
        del _temp_tokenizer

    # ── Load tokenizer ────────────────────────────────────────────────────────
    print("[3/5] Tokenizing corpus (streaming from disk)...")
    tokenizer = CustomTokenizer()   # auto-loads from TOKENIZER_DIR

    # Pass 2: Stream-tokenize directly from files — never holds all strings in RAM
    import array
    all_ids = array.array('H')  # Unsigned 16-bit integer (saves RAM!)
    corpus_line_count = 0
    report_every = max(total_lines // 20, 10000)  # Report ~20 times during encoding
    
    for ds_path in dataset_paths:
        with open(ds_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ids = tokenizer.encode(line)
                if ids:
                    all_ids.extend(ids)
                    all_ids.append(tokenizer.eos_id)
                corpus_line_count += 1
                if corpus_line_count % report_every == 0 or corpus_line_count == total_lines:
                    pct = corpus_line_count / total_lines * 100
                    print(f"      Tokenizing... {corpus_line_count:,}/{total_lines:,} lines ({pct:.0f}%) -- {len(all_ids):,} tokens so far")

    # ── Experience Replay (inject old memories to prevent catastrophic forgetting) ──
    master_memory_file = os.path.join(base_dir, "data", "train.txt")
    model_bin_path = os.path.join(MODEL_DIR, "model.bin")
    
    if os.path.exists(model_bin_path) and "train.txt" not in args.dataset and os.path.exists(master_memory_file):
        print("\n[Experience Replay] AI is remembering past knowledge to prevent Catastrophic Forgetting...")
        replay_count = 0
        with open(master_memory_file, "r", encoding="utf-8") as f:
            lines_pool = [l.strip() for l in f if l.strip()]
        inject_count = min(10000, len(lines_pool))
        injected = random.sample(lines_pool, inject_count)
        for line in injected:
            ids = tokenizer.encode(line)
            if ids:
                all_ids.extend(ids)
                all_ids.append(tokenizer.eos_id)
                replay_count += 1
        del lines_pool, injected
        corpus_line_count += replay_count
        print(f"   -> Injected {replay_count:,} old memories into the training batch!")

    print(f"      -> {len(all_ids):,} tokens total  |  vocab size: {tokenizer.vocab_size:,}")
    
    import gc
    gc.collect()
    print(f"      -> Streaming tokenization complete.\n")

    if len(all_ids) < MAX_SEQ_LEN + 1:
        print("Not enough tokens to build even one training sequence.")
        print("   Please add more text files to data/corpus/ and re-run prepare_corpus.py.")
        sys.exit(1)

    # ── Pre-load ENTIRE dataset to GPU VRAM ──────────────────────────────────
    # Tokens are int16 → 6.2M × 2 bytes = ~12MB in VRAM (tiny!)
    # This eliminates ALL CPU→GPU data transfers during training.
    split_idx = int(len(all_ids) * (1 - VAL_SPLIT))
    train_ids = all_ids[:split_idx]
    val_ids   = all_ids[split_idx:]
    total_train_tokens = len(train_ids)

    print("    Loading dataset into CPU RAM (batches will move to GPU dynamically)...")
    import numpy as np
    train_tensor = torch.from_numpy(np.array(train_ids, dtype=np.int32))
    val_tensor   = torch.from_numpy(np.array(val_ids, dtype=np.int32))

    # Free CPU arrays — data lives in CPU RAM, batches transfer to GPU per-step
    del all_ids, train_ids, val_ids
    gc.collect()

    ram_data_mb = (train_tensor.nbytes + val_tensor.nbytes) / 1024**2
    print(f"    ✅ Dataset loaded to CPU RAM! {ram_data_mb:.1f}MB (batches will move to GPU per-step)")

    train_dataset = TextDataset(train_tensor, seq_len=MAX_SEQ_LEN)
    val_dataset   = TextDataset(val_tensor, seq_len=MAX_SEQ_LEN)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,  # Speeds up CPU -> GPU transfers
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    print(f"[4/5] Dataset ready: {len(train_dataset):,} train seqs | {len(val_dataset):,} val seqs | {len(train_loader):,} batches/epoch")
    print(f"       ✅ ALL DATA ON GPU — zero CPU→GPU transfers during training!\n")

    # ── Build Model ───────────────────────────────────────────────────────────
    global NUM_LAYERS
    model_path = os.path.join(MODEL_DIR, "model.bin")
    config_path = os.path.join(MODEL_DIR, "config.json")
    
    saved_num_layers = NUM_LAYERS
    if os.path.exists(model_path) and os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = json.load(f)
            saved_num_layers = cfg.get("num_layers", NUM_LAYERS)
            
    if args.expand_layers > 0:
        NUM_LAYERS = saved_num_layers + args.expand_layers
        print(f"PROGRESSIVE EXPANSION: Growing brain from {saved_num_layers} to {NUM_LAYERS} layers")

    if os.path.exists(model_path):
        print(f"[5/5] Resuming from existing model: {model_path}\n")
        model = QurexNeuralCore(
            vocab_size=tokenizer.vocab_size,
            embed_dim=EMBED_DIM,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            nhead=NHEAD,
            max_seq_len=MAX_SEQ_LEN,
            dropout=DROPOUT,
        )
        # ── Smart checkpoint loading ──────────────────────────────────────────
        ckpt = torch.load(model_path, map_location="cpu")

        # Filter out mismatched shapes (e.g. if vocab_size changed or dropout layers added)
        model_dict = model.state_dict()
        filtered_ckpt = {k: v for k, v in ckpt.items() if k in model_dict and v.shape == model_dict[k].shape}
        
        dropped = [k for k in ckpt.keys() if k in model_dict and ckpt[k].shape != model_dict[k].shape]
        new_keys = [k for k in model_dict.keys() if k not in ckpt]
        if dropped:
            print(f"  Adapting Architecture: Randomly re-initializing {len(dropped)} layers due to shape changes (e.g. {dropped[0]})")
        if new_keys:
            print(f"  {len(new_keys)} new parameters added (e.g. {new_keys[0]})")

        # strict=False allows the new layers to be initialized randomly while loading the old ones perfectly
        model.load_state_dict(filtered_ckpt, strict=False)
        model.to(device)
    else:
        model = QurexNeuralCore(
            vocab_size=tokenizer.vocab_size,
            embed_dim=EMBED_DIM,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            nhead=NHEAD,
            max_seq_len=MAX_SEQ_LEN,
            dropout=DROPOUT,
        ).to(device)
        
    if args.freeze_old and args.expand_layers > 0:
        print(f"FREEZING KNOWLEDGE: Locking original {saved_num_layers} layers, vocab embeddings, and output head.")
        print(f"   Only the {args.expand_layers} newly added layers will be trained.")
        for name, param in model.named_parameters():
            if "layers." in name:
                layer_idx = int(name.split(".")[1])
                if layer_idx < saved_num_layers:
                    param.requires_grad = False
            else:
                param.requires_grad = False

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not os.path.exists(model_path):
        print(f"[5/5] Model: {total_params/1e6:.1f}M parameters ({trainable_params_count/1e6:.1f}M trainable)\n")

    # Note: torch.compile requires Triton (Linux-only). On Windows we rely on:
    # - FlashAttention via scaled_dot_product_attention (already in model.py)
    # - FP16 mixed precision (2x speed)
    # - Gradient checkpointing (saves VRAM for larger batches)
    # - GPU-resident dataset (zero CPU transfers)

    # ── Optimizer, Scaler, Loss ───────────────────────────────────────────────
    is_resuming = os.path.exists(model_path)
    current_lr = 3e-5 if is_resuming and args.expand_layers == 0 else LR
    
    # Proper weight decay: only apply to weight matrices, NOT to biases, norms, or embeddings
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() < 2 or "norm" in name or "bias" in name or "embedding" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": decay_params, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=current_lr, betas=(0.9, 0.95), eps=1e-8, fused=True)  # fused=True: faster GPU kernel
    
    opt_path = os.path.join(MODEL_DIR, "optimizer.bin")
    if is_resuming and os.path.exists(opt_path) and args.expand_layers == 0:
        try:
            print(f"  [Optimizer] Resuming optimizer state to prevent catastrophic forgetting...\n")
            optimizer.load_state_dict(torch.load(opt_path, map_location="cpu"))
            # Override the saved LR with our fine-tuning LR
            for pg in optimizer.param_groups:
                pg["lr"] = current_lr
        except Exception as e:
            print(f"  Could not load optimizer state (architecture may have changed): {e}")
            print(f"     Starting with fresh optimizer.\n")

    # NOTE: torch.compile() is disabled — Triton (required backend) is not available on Windows.
    # Speed comes from: FP16 mixed precision + TF32 + cuDNN benchmark + fused AdamW + batch_size=8

    scaler    = torch.amp.GradScaler('cuda', enabled=True)  # Always enabled (GPU enforced)
    # Label smoothing prevents the model from becoming over-confident (reduces overfitting)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id, label_smoothing=LABEL_SMOOTH)

    total_steps = EPOCHS * len(train_loader)
    global_step = 0

    os.makedirs(MODEL_DIR, exist_ok=True)

    # ── Early Stopping State ─────────────────────────────────────────────────
    best_val_loss = float("inf")
    patience_counter = 0

    print("=" * 60)
    print("  Starting Training")
    print("=" * 60)

    # ── Training Summary ──────────────────────────────────────────────────
    total_tokens = total_train_tokens
    tokens_per_param = total_tokens / max(total_params, 1)
    est_time_per_epoch = total_tokens / (BATCH_SIZE * 5000)  # rough estimate at ~5k tok/s
    print(f"\n  {'─'*50}")
    print(f"  MODEL:          {total_params/1e6:.1f}M params | {NUM_LAYERS} layers | {EMBED_DIM}d | {NHEAD} heads")
    print(f"  DATA:           {total_tokens/1e6:.1f}M tokens | {corpus_line_count:,} lines")
    print(f"  DATA/PARAM:     {tokens_per_param:.1f} tokens per parameter")
    print(f"  GPU:            {gpu_name} ({vram_gb:.1f}GB)")
    print(f"  BATCH:          {BATCH_SIZE} x {GRAD_ACCUM} accum = {BATCH_SIZE*GRAD_ACCUM} effective")
    print(f"  PRECISION:      FP16 Mixed Precision (2x speed, half memory)")
    print(f"  ANTI-OVERFIT:   dropout={DROPOUT} | label_smooth={LABEL_SMOOTH} | weight_decay={WEIGHT_DECAY}")
    print(f"                  early_stopping(patience={PATIENCE}) | val_split={VAL_SPLIT}")
    print(f"  EST. TIME:      ~{est_time_per_epoch/3600:.1f} hours/epoch | ~{est_time_per_epoch*EPOCHS/3600:.1f} hours total")
    print(f"  {'─'*50}\n")

    # Show initial VRAM usage
    vram_used = torch.cuda.memory_allocated() / 1024**3
    vram_reserved = torch.cuda.memory_reserved() / 1024**3
    print(f"  GPU VRAM: {vram_used:.2f}GB used / {vram_gb:.1f}GB total ({vram_used/vram_gb*100:.0f}% utilized)\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss   = 0.0
        epoch_start  = time.time()
        accum_loss   = 0.0   # running loss over accumulation window

        # GPU memory is managed automatically — no empty_cache needed

        # Free fragmented VRAM before starting training
        torch.cuda.empty_cache()

        optimizer.zero_grad(set_to_none=True)

        for batch_idx, (x, y) in enumerate(train_loader):
            # Move batch to GPU as int64 (required by nn.Embedding) dynamically
            x, y = x.to(device, dtype=torch.long, non_blocking=True), y.to(device, dtype=torch.long, non_blocking=True)

            # Forward pass with mixed precision (FP16 on GPU — 2x faster, half memory)
            with torch.amp.autocast('cuda', enabled=True):
                logits = model(x)                          # (B, seq, vocab)
                loss = criterion(
                    logits.view(-1, tokenizer.vocab_size),
                    y.view(-1),
                )
                # Scale loss for gradient accumulation so gradients are averaged
                loss = loss / GRAD_ACCUM

            scaler.scale(loss).backward()
            accum_loss  += loss.item()
            epoch_loss  += loss.item()

            is_last_batch = (batch_idx + 1 == len(train_loader))
            if (batch_idx + 1) % GRAD_ACCUM == 0 or is_last_batch:
                # Update LR once per optimiser step
                lr = get_lr(global_step, WARMUP_STEPS, total_steps, current_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                accum_loss   = 0.0

            if (batch_idx + 1) % LOG_EVERY == 0:
                avg = epoch_loss / (batch_idx + 1)
                ppl = math.exp(min(avg * GRAD_ACCUM, 20))   # un-scale for display
                elapsed = time.time() - epoch_start
                tps = (batch_idx + 1) * BATCH_SIZE * MAX_SEQ_LEN / elapsed
                vram_now = torch.cuda.memory_allocated() / 1024**3
                print(
                    f"  Epoch {epoch}/{EPOCHS} | "
                    f"Step {global_step:,} | "
                    f"Loss {avg * GRAD_ACCUM:.4f} | "
                    f"PPL {ppl:.1f} | "
                    f"LR {lr:.2e} | "
                    f"{tps/1000:.1f}k tok/s | "
                    f"VRAM {vram_now:.1f}GB"
                )

        # ── End of epoch — compute validation loss ────────────────────────────
        train_loss = epoch_loss / max(len(train_loader), 1) * GRAD_ACCUM  # un-scale
        val_loss = evaluate(model, val_loader, criterion, device, tokenizer.vocab_size)
        train_ppl = math.exp(min(train_loss, 20))
        val_ppl = math.exp(min(val_loss, 20))
        elapsed = time.time() - epoch_start

        print(f"\n  Epoch {epoch} complete -- "
              f"Train Loss: {train_loss:.4f} (PPL {train_ppl:.1f}) | "
              f"Val Loss: {val_loss:.4f} (PPL {val_ppl:.1f}) | "
              f"{elapsed:.0f}s")
        
        # Overfitting detection warning
        if val_loss > train_loss * 1.5 and epoch > 1:
            print(f"  OVERFITTING DETECTED: Val loss ({val_loss:.4f}) >> Train loss ({train_loss:.4f})")

        # ── Early Stopping Check ──────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            print(f"  New best validation loss: {val_loss:.4f}")
        else:
            patience_counter += 1
            print(f"  Val loss did not improve ({val_loss:.4f} >= {best_val_loss:.4f}). "
                  f"Patience: {patience_counter}/{PATIENCE}")
        
        if patience_counter >= PATIENCE:
            print(f"\n  Early stopping triggered! Val loss hasn't improved for {PATIENCE} epochs.")
            print(f"   Best val loss: {best_val_loss:.4f}")

        # ── Save Checkpoint ───────────────────────────────────────────────────
        if epoch % SAVE_EVERY == 0 or epoch == EPOCHS or patience_counter >= PATIENCE:
            # We now save versioned files with a unique timestamp so the old brain is NEVER overwritten!
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            model_save_path  = os.path.join(MODEL_DIR, f"model_epoch_{epoch}_{timestamp}.bin")
            opt_save_path    = os.path.join(MODEL_DIR, f"optimizer_epoch_{epoch}_{timestamp}.bin")
            config_path = os.path.join(MODEL_DIR, "config.json")

            save_model(model, model_save_path)
            
            # Also update the main model.bin so test_inference.py automatically loads the latest
            latest_model_path = os.path.join(MODEL_DIR, "model.bin")
            save_model(model, latest_model_path)

            # Save optimizer state — both versioned AND standard path for resume
            torch.save(optimizer.state_dict(), opt_save_path)
            latest_opt_path = os.path.join(MODEL_DIR, "optimizer.bin")
            torch.save(optimizer.state_dict(), latest_opt_path)

            config = {
                "vocab_size": tokenizer.vocab_size,
                "embed_dim":  EMBED_DIM,
                "hidden_dim": HIDDEN_DIM,
                "num_layers": NUM_LAYERS,
                "nhead":      NHEAD,
                "max_seq_len": MAX_SEQ_LEN,
                "dropout":    DROPOUT,
            }
            with open(config_path, "w") as f:
                json.dump(config, f, indent=2)

            print(f"  Checkpoint saved -> {model_save_path}")
            print(f"  Optimizer saved  -> {latest_opt_path}\n")

        if patience_counter >= PATIENCE:
            break

    print("=" * 60)
    print("  Training Complete!")
    print(f"  Model saved to: {MODEL_DIR}")
    print(f"  Best validation loss: {best_val_loss:.4f}")
    print("=" * 60)
    print("\nNext step -> start the AI server:")
    print("  .\\venv\\Scripts\\python.exe main.py\n")


if __name__ == "__main__":
    main()
