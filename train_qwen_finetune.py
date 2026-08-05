"""
QurexAI — Qwen 2.5 Fine-Tuning Script
=======================================
Fine-tunes the local Qwen 2.5 model on your custom dataset using QLoRA.
Optimized for 6GB VRAM GPUs (RTX 3050 Laptop).
"""

import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# 1. Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "Qwen2.5-1.5B-Instruct")
DATA_FILE = os.path.join(BASE_DIR, "data", "train_10K_chatml.txt") # Change this to 1M if you want
OUTPUT_DIR = os.path.join(BASE_DIR, "storage", "qwen_finetuned")

# 2. QLoRA Configuration (4-bit compression for 6GB VRAM)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

def main():
    print("=" * 60)
    print(f"Loading Local Model: {MODEL_DIR}")
    print("=" * 60)
    
    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load Compressed Model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    
    model = prepare_model_for_kbit_training(model)
    
    # LoRA Config (Adds a small adapter instead of training all 1.5B params)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 3. Load Dataset
    print(f"\nLoading Dataset: {DATA_FILE}")
    # The dataset is a raw text file formatted in ChatML
    dataset = load_dataset("text", data_files={"train": DATA_FILE})
    
    # 4. Training Arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1, # Very small for 6GB VRAM
        gradient_accumulation_steps=16, # Simulates a larger batch size
        warmup_steps=100,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=50,
        max_steps=1000, # Adjust depending on how long you want to train
        optim="paged_adamw_8bit",
        save_strategy="steps",
        save_steps=200,
        report_to="none"
    )
    
    # 5. Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        dataset_text_field="text",
        max_seq_length=512, # Keeps memory usage low
        tokenizer=tokenizer,
        args=training_args,
    )
    
    # 6. Start Fine-Tuning
    print("\nStarting QLoRA Fine-Tuning...")
    trainer.train()
    
    # 7. Save Final Model
    print(f"\nSaving fine-tuned adapter to {OUTPUT_DIR}/final")
    trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "final"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final"))
    print("Done!")

if __name__ == "__main__":
    main()
