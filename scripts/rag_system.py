import torch
import json
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
from peft import PeftModel
import faiss
import os

BASE_MODEL = "/root/autodl-tmp/models/Qwen/Qwen2.5-7B-Instruct"
LORA_MODEL = "/root/autodl-tmp/rag-finetune/models/qwen-lora/final"
EMBED_MODEL = "/root/autodl-tmp/models/iic/nlp_gte_sentence-embedding_chinese-large"
CORPUS_FILE = "/root/autodl-tmp/rag-finetune/data/papers_fulltext.jsonl"
INDEX_FILE = "/root/autodl-tmp/rag-finetune/data/faiss.index"
CHUNKS_FILE = "/root/autodl-tmp/rag-finetune/data/chunks.json"

def load_corpus():
    chunks = []
    with open(CORPUS_FILE, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            chunks.append(item["text"])
    return chunks

def get_embeddings(texts, embed_tokenizer, embed_model, batch_size=32):
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        inputs = embed_tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = embed_model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0, :]
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
        all_embeddings.append(embeddings.cpu().numpy())
    return np.vstack(all_embeddings).astype("float32")

def build_index(embed_tokenizer, embed_model):
    print("loading corpus...")
    chunks = load_corpus()
    print("chunks:", len(chunks))
    embeddings = get_embeddings(chunks, embed_tokenizer, embed_model)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))
    faiss.write_index(index, INDEX_FILE)
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    print("index done:", index.ntotal)
    return index, chunks

def retrieve(query, index, chunks, embed_tokenizer, embed_model, top_k=3):
    inputs = embed_tokenizer([query], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = embed_model(**inputs)
        q_emb = outputs.last_hidden_state[:, 0, :]
        q_emb = torch.nn.functional.normalize(q_emb, dim=-1).cpu().numpy().astype("float32")
    scores, indices = index.search(q_emb, top_k)
    return [chunks[i] for i in indices[0]]

def generate_answer(question, context, tokenizer, model):
    prompt = "Answer the question based on the context.\nContext: " + context + "\nQuestion: " + question + "\nAnswer:"
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=512, temperature=0.7, do_sample=True)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

def main():
    print("loading embed model...")
    embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    embed_model = AutoModel.from_pretrained(EMBED_MODEL, torch_dtype=torch.float16).to("cuda")
    embed_model.eval()
    if os.path.exists(INDEX_FILE):
        print("loading existing index...")
        index = faiss.read_index(INDEX_FILE)
        with open(CHUNKS_FILE, encoding="utf-8") as f:
            chunks = json.load(f)
    else:
        index, chunks = build_index(embed_tokenizer, embed_model)
    print("loading finetuned model...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base_model, LORA_MODEL)
    model.eval()
    print("RAG system ready. Enter q to quit.")
    while True:
        question = input("Question: ").strip()
        if question.lower() == "q":
            break
        docs = retrieve(question, index, chunks, embed_tokenizer, embed_model)
        context = "\n---\n".join(docs)
        answer = generate_answer(question, context, tokenizer, model)
        print("Answer:", answer)

if __name__ == "__main__":
    main()
