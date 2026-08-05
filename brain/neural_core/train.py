import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from brain.neural_core.model import QurexNeuralCore, save_model
from tokenizer.phrase_encoder import CustomTokenizer
from learning.experience_collector.dataset import DatasetBuilder, build_training_data

def get_real_data(tokenizer, conversations):
    """Parses real conversational data into sequence tokens."""
    X = []
    Y = []
    
    max_len = 100
    for item in conversations:
        q = item["input"]
        a = item["output"]
        q_ids = tokenizer.encode(q)
        a_ids = tokenizer.encode(a)
        
        # We form the full generative sequence: Prompt + Answer + EOS
        seq = q_ids + a_ids + [tokenizer.eos_id]
        
        # Pad to max_len (we use 0 for padding, which is '!' in gpt2, but we ignore_index=0 anyway)
        if len(seq) > max_len:
            seq = seq[:max_len]
        else:
            seq = seq + [0] * (max_len - len(seq)) # <pad>
            
        # For Next-Token Prediction: Input is seq[:-1], Target is seq[1:]
        X.append(seq[:-1])
        Y.append(seq[1:])
        
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)

def train_and_evaluate():
    print("Loading Custom Tokenizer...")
    tokenizer = CustomTokenizer()
    
    print("Generating dataset from real text...")
    conversations = build_training_data()
    
    if len(conversations) == 0:
        print("Error: The AI's memory database is completely empty!")
        print("Please upload training data via the Chat UI before running train.py.")
        return
    
    print("Building Word-Level Vocabulary...")
    corpus = []
    for item in conversations:
        corpus.append(item["input"])
        corpus.append(item["output"])
    tokenizer.build_vocab(corpus)
    
    print(f"Vocabulary Size: {tokenizer.vocab_size}")
    
    X_full, y_full = get_real_data(tokenizer, conversations)
    
    # 80/20 Validation Split to detect Overfitting
    dataset_size_full = len(X_full)
    if dataset_size_full >= 5:
        split_idx = int(dataset_size_full * 0.8)
        indices = torch.randperm(dataset_size_full)
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        X_train, y_train = X_full[train_indices], y_full[train_indices]
        X_val, y_val = X_full[val_indices], y_full[val_indices]
        print(f"Data Split: {len(X_train)} Training Examples, {len(X_val)} Validation Examples.")
    else:
        print("Data Split: Dataset too small for validation split. Using all data for training.")
        X_train, y_train = X_full, y_full
        X_val, y_val = X_full, y_full
    
    vocab_size = tokenizer.vocab_size
    
    # Dynamic architecture scaling
    # BPE Vocab is massive (50k+). We keep the embedding dimensions lightweight for CPU
    embed_dim = 128
    hidden_dim = 256
    num_layers = 2
    
    # If the user has a massive dataset, we can increase the depth
    if len(conversations) > 20000:
        embed_dim = 256
        hidden_dim = 512
        num_layers = 4
        
    print(f"Architecture -> Embed: {embed_dim}, Hidden: {hidden_dim}, Layers: {num_layers}")
    
    print("Initializing Generative QurexNeuralCore Model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    model = QurexNeuralCore(vocab_size, embed_dim, hidden_dim, num_layers).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=0) # Ignore <pad> token in loss
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-5)
    dataset_size = len(conversations)
    if dataset_size >= 10000:
        max_epochs = 20
    elif dataset_size >= 5000:
        max_epochs = 50
    elif dataset_size >= 1000:
        max_epochs = 100
    else:
        max_epochs = 150
        
    batch_size = 32
    target_loss = 0.05
    print(f"Starting training with early stopping at error < {target_loss}...\n")
    
    best_val_loss = float('inf')
    overfit_counter = 0
    best_model_state = None
    final_train_loss = 0
    
    for epoch in range(max_epochs):
        model.train()
        total_loss = 0
        num_batches = 0
        
        # Shuffle train dataset
        indices = torch.randperm(X_train.size(0))
        X_train_shuffled = X_train[indices]
        y_train_shuffled = y_train[indices]
        
        for i in range(0, X_train.size(0), batch_size):
            X_batch = X_train_shuffled[i:i+batch_size].to(device)
            y_batch = y_train_shuffled[i:i+batch_size].to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch) 
            outputs = outputs.view(-1, vocab_size)
            targets = y_batch.view(-1)
            
            loss = criterion(outputs, targets)
            loss.backward()
            
            # Gradient clipping to prevent gradient explosions
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
        train_loss = total_loss / num_batches
        final_train_loss = train_loss
        
        # Validation Pass (True Error rate)
        model.eval()
        val_loss = 0
        val_batches = 0
        with torch.no_grad():
            for i in range(0, X_val.size(0), batch_size):
                X_vbatch = X_val[i:i+batch_size].to(device)
                y_vbatch = y_val[i:i+batch_size].to(device)
                v_outputs = model(X_vbatch)
                v_outputs = v_outputs.view(-1, vocab_size)
                v_targets = y_vbatch.view(-1)
                v_loss = criterion(v_outputs, v_targets)
                val_loss += v_loss.item()
                val_batches += 1
                
        val_loss = val_loss / val_batches if val_batches > 0 else train_loss
        
        print(f"Epoch {epoch+1}/{max_epochs} - Train Error: {train_loss:.4f} | Validation Error: {val_loss:.4f}")
        
        # Overfit Detection Engine
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            overfit_counter = 0
            # Save the healthy weights!
            import copy
            best_model_state = copy.deepcopy(model.state_dict())
        else:
            # Validation error is rising! The model is over-training on the training data.
            overfit_counter += 1
            if overfit_counter >= 3:
                print(f"\n[WARNING] MODEL OVER-FIT DETECTED! The AI is memorizing the training data but failing on new data.")
                print(f"Emergency Stop: Reverting neural weights back to the healthiest epoch to prevent brain rot.")
                model.load_state_dict(best_model_state)
                break
                
        # Perfect Score Check
        if train_loss < target_loss:
            print(f"\n[SUCCESS] AI reached optimal performance at epoch {epoch+1}! (Train Error: {train_loss:.4f})")
            model.load_state_dict(best_model_state) # Ensure we save the best val state
            break

    # Underfit Detection Engine
    if final_train_loss > 1.5 and overfit_counter < 3:
        print(f"\n[WARNING] MODEL UNDER-FIT DETECTED! The AI failed to grasp the core concepts.")
        print("Recommendation: You need to increase max epochs or expand your dataset!")
            
    print("\nTraining complete. Saving generative weights and config...")
    
    save_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "storage", "model_versions")
    save_path = os.path.join(save_dir, "model.bin")
    config_path = os.path.join(save_dir, "config.json")
    
    import json
    with open(config_path, "w") as f:
        json.dump({"embed_dim": embed_dim, "hidden_dim": hidden_dim, "num_layers": num_layers}, f)
        
    save_model(model, save_path)
    print(f"Model successfully saved to {save_path}")

if __name__ == "__main__":
    train_and_evaluate()
