import os
import json
import fitz  # PyMuPDF
from PIL import Image
import io

def prepare_real_dataset():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Directories
    pdf_dir = os.path.join(base_dir, "data", "real_pdfs")
    img_dir = os.path.join(base_dir, "data", "vision_images")
    output_jsonl = os.path.join(base_dir, "data", "real_data_pending.jsonl")
    
    # Ensure directories exist
    os.makedirs(pdf_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    
    # Check if there are PDFs
    pdf_files = [f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf")]
    
    if not pdf_files:
        print(f"No PDFs found in {pdf_dir}.")
        print("Please place your real engineering PDFs in that folder and run this script again.")
        return
        
    print(f"Found {len(pdf_files)} PDFs. Processing...")
    
    processed_data = []
    
    for pdf_file in pdf_files:
        pdf_path = os.path.join(pdf_dir, pdf_file)
        
        try:
            doc = fitz.open(pdf_path)
            
            # For simplicity, we process the first page of each PDF. 
            # (Engineering plans are often 1 page or have the main drawing on page 1).
            page = doc[0]
            
            # 1. Render to Image
            # dpi=200 is a good balance between quality and file size for the Vision Encoder
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            
            # Save Image
            image_filename = f"real_{os.path.splitext(pdf_file)[0]}.jpg"
            image_path = os.path.join(img_dir, image_filename)
            img.save(image_path, quality=85)
            
            # 2. Extract Text (Native PDF Text)
            # This is fast and captures standard digital text. 
            # If the PDF is a scanned image, it will be empty and you can use EasyOCR later.
            blocks = page.get_text("blocks")
            text_lines = []
            for block in blocks:
                if block[6] == 0:  # Text block
                    text = block[4].strip()
                    if text:
                        text_lines.append(text.replace('\n', ' '))
            
            ocr_text = " | ".join(text_lines)[:800] # Keep a reasonable length for context
            
            doc.close()
            
            # 3. Create Pending Data Entry
            entry = {
                "pdf_source": pdf_file,
                "image_filename": image_filename,
                "extracted_text": ocr_text,
                "user_prompt": "What materials and quantities are indicated on this plan?", # You can change this
                "expected_response": "[TYPE YOUR MATERIAL LIST HERE]" # FILL THIS IN LATER
            }
            
            processed_data.append(entry)
            print(f"Successfully processed {pdf_file}")
            
        except Exception as e:
            print(f"Error processing {pdf_file}: {e}")
            
    # Save to JSONL for review
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for entry in processed_data:
            f.write(json.dumps(entry) + "\n")
            
    print(f"\n[DONE] Processed {len(processed_data)} PDFs.")
    print(f"Images saved to: {img_dir}")
    print(f"Pending Q&A file saved to: {output_jsonl}")
    print("\nNEXT STEPS:")
    print("1. Open the 'real_data_pending.jsonl' file.")
    print("2. Replace '[TYPE YOUR MATERIAL LIST HERE]' with the actual answer for each drawing.")
    print("3. Run the compiler script (to be provided) to generate your final ChatML training dataset!")

if __name__ == "__main__":
    prepare_real_dataset()
