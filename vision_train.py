import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import math
import time
from PIL import Image
import torchvision.transforms as transforms
import torchvision.models as models
import re

base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_dir)

from tokenizer.phrase_encoder import CustomTokenizer
from brain.neural_core.model import QurexNeuralCore

MODEL_DIR = os.path.join(base_dir, "storage", "model_versions")
CONFIG_PATH = os.path.join(MODEL_DIR, "config.json")

class TextDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_seq_len=512):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples = []
        
        with open(data_path, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]
            
        for line in lines:
            tokens = self.tokenizer.encode(line)
            if len(tokens) > 1:
                if len(tokens) > self.max_seq_len + 1:
                    tokens = tokens[:self.max_seq_len + 1]
                self.samples.append(tokens)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        tokens = self.samples[idx]
        pad_len = self.max_seq_len + 1 - len(tokens)
        padded_tokens = tokens + [self.tokenizer.pad_id] * pad_len
        x = torch.tensor(padded_tokens[:-1], dtype=torch.long)
        y = torch.tensor(padded_tokens[1:], dtype=torch.long)
        return x, y

class VisionTextDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_seq_len=512):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples = []
        
        with open(data_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # Split by <|im_start|>system to get distinct conversations
        conversations = content.split("<|im_start|>system")
        
        for conv in conversations:
            if not conv.strip():
                continue
            
            # Find image tag
            img_match = re.search(r'<image:\s*([^>]+)>', conv)
            if img_match:
                img_path = img_match.group(1).strip()
                # Clean text: remove image tag
                clean_text = re.sub(r'<image:\s*[^>]+>', '', conv)
                
                # Tokenize text
                tokens = self.tokenizer.encode("<|im_start|>system" + clean_text)
                if len(tokens) > 1:
                    # Truncate
                    if len(tokens) > self.max_seq_len + 1:
                        tokens = tokens[:self.max_seq_len + 1]
                    
                    self.samples.append({
                        "image_path": img_path,
                        "tokens": tokens
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load and transform image
        try:
            # Check both folders (synthetic data vs real data)
            path_a = os.path.join(base_dir, "data", "vision_dataset", sample["image_path"])
            path_b = os.path.join(base_dir, "data", "vision_images", sample["image_path"])
            
            if os.path.exists(path_b):
                full_img_path = path_b
            else:
                full_img_path = path_a
                
            img = Image.open(full_img_path).convert("RGB")
        except Exception as e:
            # Fallback to dummy white image if missing
            print(f"WARNING: Image not found for {sample['image_path']}")
            img = Image.new('RGB', (224, 224), color='white')
            
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        img_tensor = transform(img)
        
        # Prepare text tensors
        tokens = sample["tokens"]
        # Pad sequence
        pad_len = self.max_seq_len + 1 - len(tokens)
        padded_tokens = tokens + [self.tokenizer.pad_id] * pad_len
        
        x = torch.tensor(padded_tokens[:-1], dtype=torch.long)
        y = torch.tensor(padded_tokens[1:], dtype=torch.long)
        
        return img_tensor, x, y

def get_vit_features(vit, x):
    # Extract all 197 patches (1 class token + 196 patch tokens)
    x = vit._process_input(x)
    n = x.shape[0]
    batch_class_token = vit.class_token.expand(n, -1, -1)
    x = torch.cat([batch_class_token, x], dim=1)
    features = vit.encoder(x)
    return features

def main():
    print("=======================================================")
    print("  QurexAI — Vision-Language Model (VLM) Fine-Tuning")
    print("=======================================================\n")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load architecture config from config.json (must match the trained text model)
    import json as _json
    _cfg_embed = 768
    _cfg_hidden = 3072
    _cfg_layers = 12
    _cfg_nhead = 12
    _cfg_max_seq = 512
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as _cf:
            _cfg = _json.load(_cf)
            _cfg_embed = _cfg.get("embed_dim", 768)
            _cfg_hidden = _cfg.get("hidden_dim", 3072)
            _cfg_layers = _cfg.get("num_layers", 12)
            _cfg_nhead = _cfg.get("nhead", 12)
            _cfg_max_seq = _cfg.get("max_seq_len", 512)
        print(f"Loaded config.json: {_cfg_layers} layers, {_cfg_embed}d, max_seq={_cfg_max_seq}")
    else:
        print("WARNING: config.json not found, using default architecture (768d, 12 layers, seq=512)")

    VLM_MAX_SEQ = max(_cfg_max_seq, 512)  # VLM needs at least 512 for image+text

    # Load Tokenizer
    tokenizer = CustomTokenizer()
    
    # Load Dataset
    data_path = os.path.join(base_dir, "data", "train_vision_chatml.txt")
    if not os.path.exists(data_path):
        print(f"Error: Vision dataset not found at {data_path}. Please run generate_vision_dataset.py first.")
        return
        
    dataset = VisionTextDataset(data_path, tokenizer, max_seq_len=VLM_MAX_SEQ)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, pin_memory=True)
    
    # Load Text Dataset for Experience Replay
    print("Loading Text Dataset for Experience Replay...")
    text_data_path = os.path.join(base_dir, "data", "train_10K_chatml.txt")
    if not os.path.exists(text_data_path):
        print(f"Error: Text dataset not found at {text_data_path}.")
        return
    text_dataset = TextDataset(text_data_path, tokenizer, max_seq_len=min(_cfg_max_seq, 256))
    text_dataloader = DataLoader(text_dataset, batch_size=4, shuffle=True, pin_memory=True)
    text_iter = iter(text_dataloader)
    
    # Load Vision Encoder (ViT-B/32)
    print("Loading Vision Encoder (ViT-B/16)...")
    vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    # Remove classification head to get raw features
    # Actually, ViT-B/16 hidden_dim is 768.
    vit.heads = nn.Identity() 
    vit = vit.to(device)
    vit.eval() # Freeze vision encoder
    
    for param in vit.parameters():
        param.requires_grad = False
        
    # Load LLM Core
    print("Loading LLM Core...")
    model = QurexNeuralCore(
        vocab_size=tokenizer.vocab_size,
        embed_dim=_cfg_embed,
        hidden_dim=_cfg_hidden,
        num_layers=_cfg_layers,
        nhead=_cfg_nhead,
        max_seq_len=VLM_MAX_SEQ,
        dropout=0.10,
        vision_dim=768 # torchvision vit_b_16 hidden size is 768
    )
    
    model_path = os.path.join(MODEL_DIR, "model.bin")
    if os.path.exists(model_path):
        print("Resuming from existing model to preserve text knowledge...")
        ckpt = torch.load(model_path, map_location="cpu")
        if "freqs_cis" in ckpt and ckpt["freqs_cis"].shape != model.freqs_cis.shape:
            print(f"Adapting Architecture: Expanding max sequence length (freqs_cis resized from {ckpt['freqs_cis'].shape} to {model.freqs_cis.shape})")
            del ckpt["freqs_cis"]
        model.load_state_dict(ckpt, strict=False)        
    model = model.to(device)
    
    # Optimizer (Only train vision_projector if desired, or whole model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    scaler = torch.amp.GradScaler('cuda', enabled=True)
    
    EPOCHS = 3
    print("\nStarting Vision Fine-tuning...")
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        
        for batch_idx, (imgs, x_vis, y_vis) in enumerate(dataloader):
            # --- COMBINED LOSS: Vision + Text Experience Replay ---
            # Accumulate both losses before a single optimizer step to prevent
            # sequential weight overwriting (BUG FIX).
            imgs = imgs.to(device)
            x_vis = x_vis.to(device)
            y_vis = y_vis.to(device)
            
            # Extract vision features (197 patches)
            with torch.no_grad():
                img_features = get_vit_features(vit, imgs) # shape: (bsz, 50, 768)
                
            optimizer.zero_grad()
            
            # 1. VISION LOSS
            with torch.amp.autocast('cuda', enabled=True):
                logits_vis = model(x_vis, image_features=img_features)
                num_patches = img_features.shape[1]
                logits_vis = logits_vis[:, num_patches:, :] # Ignore the prediction for the vision tokens itself
                loss_vis = criterion(logits_vis.reshape(-1, tokenizer.vocab_size), y_vis.reshape(-1))
                
            # 2. TEXT LOSS (EXPERIENCE REPLAY)
            try:
                x_txt, y_txt = next(text_iter)
            except StopIteration:
                text_iter = iter(text_dataloader)
                x_txt, y_txt = next(text_iter)
                
            x_txt = x_txt.to(device)
            y_txt = y_txt.to(device)
            
            with torch.amp.autocast('cuda', enabled=True):
                # No image features passed! Just pure text to retain knowledge
                logits_txt = model(x_txt)
                loss_txt = criterion(logits_txt.reshape(-1, tokenizer.vocab_size), y_txt.reshape(-1))

            # 3. COMBINED LOSS — single optimizer step with weighted sum
            combined_loss = 0.5 * loss_vis + 0.5 * loss_txt
            scaler.scale(combined_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += combined_loss.item()
            
            if (batch_idx + 1) % 10 == 0:
                print(f"Epoch {epoch}/{EPOCHS} | Step {batch_idx+1}/{len(dataloader)} | Vis Loss: {loss_vis.item():.4f} | Txt Loss: {loss_txt.item():.4f} | Combined: {combined_loss.item():.4f}")
                
        print(f"Epoch {epoch} finished. Average Combined Loss: {total_loss/len(dataloader):.4f}")
        torch.save(model.state_dict(), model_path)
        print("Model saved!\n")

if __name__ == "__main__":
    main()
