import torch
import json
import numpy as np
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
from peft import PeftModel
import faiss
import os

BASE_MODEL = "/root/autodl-tmp/models/Qwen/Qwen2.5-7B-Instruct"
LORA_MODEL = "/root/autodl-tmp/rag-finetune/models/qwen-lora/final"
EMBED_MODEL = "/root/autodl-tmp/models/iic/nlp_gte_sentence-embedding_chinese-large"
INDEX_FILE = "/root/autodl-tmp/rag-finetune/data/faiss.index"
CHUNKS_FILE = "/root/autodl-tmp/rag-finetune/data/chunks.json"

embed_tokenizer = None
embed_model = None
index = None
chunks = None
tokenizer = None
model = None

def load_models():
    global embed_tokenizer, embed_model, index, chunks, tokenizer, model
    embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    embed_model = AutoModel.from_pretrained(EMBED_MODEL, torch_dtype=torch.float16).to("cuda")
    embed_model.eval()
    index = faiss.read_index(INDEX_FILE)
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base_model, LORA_MODEL)
    model.eval()
    print("All models loaded.")

def retrieve(query, top_k=3):
    inputs = embed_tokenizer([query], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = embed_model(**inputs)
        q_emb = outputs.last_hidden_state[:, 0, :]
        q_emb = torch.nn.functional.normalize(q_emb, dim=-1).cpu().numpy().astype("float32")
    scores, indices = index.search(q_emb, top_k)
    return [chunks[i] for i in indices[0]], scores[0].tolist()

def answer(question, history):
    if not question.strip():
        return "", history, ""
    docs, scores = retrieve(question)
    context = "\n---\n".join(docs)
    prompt = "Answer the question based on the context.\nContext: " + context + "\nQuestion: " + question + "\nAnswer:"
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=512, temperature=0.7, do_sample=True)
    ans = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    history = history or []
    history.append((question, ans))
    ref = "\n\n".join([f"[{i+1}] score={scores[i]:.3f}\n{doc[:300]}..." for i, doc in enumerate(docs)])
    return "", history, ref

css = """
body, .gradio-container {
    background: #000;
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', sans-serif;
}
.gradio-container { max-width: 1100px; margin: 0 auto; }
h1 {
    text-align: center;
    font-size: 2.8em;
    font-weight: 700;
    background: linear-gradient(135deg, #fff 0%, #888 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -1px;
}
.subtitle { text-align: center; color: #555; font-size: 0.9em; letter-spacing: 3px; text-transform: uppercase; margin-bottom: 32px; }
"""

with gr.Blocks(css=css, title="PaperMind") as demo:
    gr.HTML("<h1>PaperMind</h1>")
    gr.HTML("<p class='subtitle'>Academic Paper Intelligence · Qwen2.5 + RAG + QLoRA</p>")
    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(height=480, label="")
            with gr.Row():
                inp = gr.Textbox(placeholder="Ask anything about AI research...", show_label=False, scale=4)
                submit = gr.Button("Ask", variant="primary", scale=1)
            clear = gr.Button("Clear")
        with gr.Column(scale=1):
            gr.Markdown("### Retrieved Sources")
            ref_box = gr.Textbox(label="", lines=22, interactive=False)
    state = gr.State([])
    submit.click(answer, [inp, state], [inp, chatbot, ref_box])
    inp.submit(answer, [inp, state], [inp, chatbot, ref_box])
    clear.click(lambda: ([], [], ""), None, [state, chatbot, ref_box])

print("Loading models...")
load_models()
demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
