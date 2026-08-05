import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(base_dir)

from brain.neural_core.model import save_model
from learning.experience_collector.dataset import DatasetBuilder


class OnlineLearner:
    """Instantly retrains the model on newly learned facts."""

    def __init__(self, reasoning_engine):
        self.reasoning = reasoning_engine

    def learn_fact(self, question: str, fact: str):
        """Runs a fast backprop burst to memorize a new fact."""
        custom_model = getattr(self.reasoning, "model", None)
        if not fact or not custom_model:
            return

        print(f"[OnlineLearner] Memorizing: {fact[:80]}...")
        model = self.reasoning.model
        tokenizer = self.reasoning.tokenizer

        # Get core memories for experience replay
        raw_data = DatasetBuilder.get_core_dataset()

        # Build flat list of (input_text, output_text) pairs
        training_pairs = []
        for item in raw_data:
            if isinstance(item, dict):
                inp = item.get("input", "")
                out = item.get("output", "")
                if inp and out:
                    training_pairs.append((inp, out))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                training_pairs.append((str(item[0]), str(item[1])))

        # Add the new fact
        training_pairs.append((question, fact))

        if not training_pairs:
            return

        max_len = 256
        X, Y = [], []

        for q_text, a_text in training_pairs:
            q_ids = tokenizer.encode(q_text)
            a_ids = tokenizer.encode(a_text) + [tokenizer.eos_id]
            seq = q_ids + a_ids

            if len(seq) > max_len:
                seq = seq[:max_len]
            else:
                seq = seq + [tokenizer.pad_id] * (max_len - len(seq))

            X.append(seq[:-1])
            Y.append(seq[1:])

        device = next(model.parameters()).device
        X_tensor = torch.tensor(X, dtype=torch.long).to(device)
        Y_tensor = torch.tensor(Y, dtype=torch.long).to(device)

        criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

        model.train()
        for step in range(5):
            optimizer.zero_grad(set_to_none=True)
            logits = model(X_tensor)
            loss = criterion(
                logits.view(-1, tokenizer.vocab_size),
                Y_tensor.view(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()

        model_path = os.path.join(base_dir, "storage", "model_versions", "model.bin")
        save_model(model, model_path)
        print(f"[OnlineLearner] ✓ Weights updated. Loss: {loss.item():.4f}")
