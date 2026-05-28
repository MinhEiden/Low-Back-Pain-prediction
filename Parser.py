import medspacy
import json
from pathlib import Path

print("Đang tải mô hình NLP Y khoa (en_core_sci_sm)...")
try:
    nlp = medspacy.load("en_core_sci_sm", enable=["tok2vec", "tagger", "attribute_ruler", "lemmatizer", "ner", "medspacy_context"])
    
    if "sentencizer" not in nlp.pipe_names:
        nlp.add_pipe("sentencizer", before="ner")
        
except Exception as e:
    print(f"LỖI KHỞI TẠO MÔ HÌNH: {e}")
    exit()

def expand_entity_span(ent):
    min_idx = ent.start
    max_idx = ent.end - 1
    
    while min_idx > 0:
        prev_token = ent.doc[min_idx - 1]
        if prev_token.pos_ in ["ADJ", "NOUN", "NUM"] or prev_token.text.lower() in ["severe", "mild", "extreme"]:
            min_idx -= 1
        else:
            break
            
    return ent.doc[min_idx : max_idx + 1].text

def process_clinical_text(text):
    doc = nlp(text)
    results = []
    
    for sent in doc.sents:
        for ent in sent.ents:
            expanded_chunk = expand_entity_span(ent)
            context_labels = [modifier.category for modifier in ent._.modifiers]
            
            box_destination = "Current_Symptoms_Box" 
            if "HISTORICAL" in context_labels:
                box_destination = "Past_History_Box"
            elif "NEGATED" in context_labels:
                box_destination = "Negative_Symptoms_Box"
            elif "FAMILY" in context_labels:
                box_destination = "Family_History_Box"
                
            results.append({
                "original_core": ent.text,
                "expanded_chunk": expanded_chunk,
                "context_modifiers": context_labels,
                "destination_box": box_destination,
                "source_sentence": sent.text.strip()
            })
            
    return results

def main():
    base_dir = Path(__file__).resolve().parent
    
    resolved_dir = base_dir / "data" / "output_resolved"
    boxed_dir = base_dir / "data" / "output_boxed"
    boxed_dir.mkdir(parents=True, exist_ok=True)
    
    if not resolved_dir.exists():
        print(f"Lỗi: Không tìm thấy thư mục đầu vào {resolved_dir}")
        return

    files = sorted([f for f in resolved_dir.glob("*.txt") if f.is_file()])[:20]
    
    if not files:
        print("Không có file .txt nào trong thư mục output_resolved.")
        return

    print(f"Đã tìm thấy {len(files)} file để test. Bắt đầu trích xuất và phân hộp...")
    
    success_count = 0
    
    for file_path in files:
        file_name = file_path.name
        out_name = file_name.replace("resolved_", "boxed_").replace(".txt", ".json")
        out_path = boxed_dir / out_name
        
        print(f" - Đang xử lý: {file_name} -> {out_name}")
        
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
                
            parsed_data = process_clinical_text(text)
            
            output_dict = {
                "document_id": file_path.stem,
                "extracted_entities": parsed_data
            }
            
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(output_dict, f, indent=4, ensure_ascii=False)
                
            success_count += 1
            
        except Exception as e:
            print(f"   -> [LỖI] Không thể xử lý file {file_name}: {e}")

    print(f"\n[HOÀN TẤT TEST] Trích xuất thành công {success_count}/{len(files)} file.")
    print(f"Kết quả được lưu tại: {boxed_dir}")

if __name__ == "__main__":
    main()