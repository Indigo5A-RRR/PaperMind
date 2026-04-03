import fitz  # pymupdf
import json
import os

PDF_DIR = "/root/autodl-tmp/rag-finetune/data/papers"
OUTPUT_FILE = "/root/autodl-tmp/rag-finetune/data/papers_fulltext.jsonl"

def extract_text(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text.strip()

def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

def main():
    pdfs = [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]
    print(f"共找到 {len(pdfs)} 个PDF文件")
    total_chunks = 0
    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for i, pdf_file in enumerate(pdfs):
            pdf_path = os.path.join(PDF_DIR, pdf_file)
            try:
                text = extract_text(pdf_path)
                if len(text) < 100:
                    continue
                chunks = chunk_text(text)
                paper_id = pdf_file.replace(".pdf", "")
                for j, chunk in enumerate(chunks):
                    out.write(json.dumps({
                        "paper_id": paper_id,
                        "chunk_id": j,
                        "text": chunk
                    }, ensure_ascii=False) + "\n")
                total_chunks += len(chunks)
                print(f"[{i+1}/{len(pdfs)}] {pdf_file} -> {len(chunks)} 个片段")
            except Exception as e:
                print(f"  失败: {pdf_file}: {e}")
    print(f"\n完成！共生成 {total_chunks} 个文本片段")
    print(f"保存至: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
