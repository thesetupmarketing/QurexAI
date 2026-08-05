import os
import json

def compile_dataset():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_jsonl = os.path.join(base_dir, "data", "real_data_pending.jsonl")
    output_chatml = os.path.join(base_dir, "data", "train_vision_chatml.txt")
    
    if not os.path.exists(input_jsonl):
        print(f"Error: Could not find {input_jsonl}")
        print("Please run prepare_real_dataset.py first.")
        return
        
    compiled_entries = 0
    
    # Read the pending data
    with open(output_chatml, "a", encoding="utf-8") as out_f:
        with open(input_jsonl, "r", encoding="utf-8") as in_f:
            for line in in_f:
                line = line.strip()
                if not line:
                    continue
                    
                entry = json.loads(line)
                
                filename = entry["image_filename"]
                ocr_text = entry["extracted_text"]
                
                # Unsupervised Multimodal Format: Image + OCR Text
                # We do not use questions or answers. The AI just learns to correlate the image with the text!
                
                out_f.write("<|im_start|>system\n")
                out_f.write("You are QurexAI, an expert engineering assistant with deep visual layout understanding. You can visually analyze 2D blueprints.<|im_end|>\n")
                
                out_f.write("<|im_start|>user\n")
                out_f.write(f"<image: {filename}>\nI am studying this engineering drawing. The extracted data from this plan is: {ocr_text}<|im_end|>\n\n")
                
                compiled_entries += 1
                
    print(f"\n[DONE] Compiled {compiled_entries} real images into {output_chatml} for Unsupervised Multimodal Training!")
    print("Because we removed the Questions and Answers, the AI will simply look at the Image and learn the OCR text natively.")
    print("You can now run 'python vision_train.py' to train your AI on the real images!")

if __name__ == "__main__":
    compile_dataset()
