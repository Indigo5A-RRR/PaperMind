# PaperMind 🧠

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-red?style=flat-square&logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Model](https://img.shields.io/badge/Model-Qwen2.5--7B-purple?style=flat-square)
![Method](https://img.shields.io/badge/Method-QLoRA-orange?style=flat-square)

**An intelligent academic paper Q&A system combining QLoRA fine-tuning and Retrieval-Augmented Generation**

[Demo](#demo) • [Architecture](#architecture) • [Dataset](#dataset) • [Training](#training) • [Product PRD](docs/PaperMind_PRD.md) • [Quick Start](#quick-start)

</div>

---

## Overview

PaperMind addresses a key challenge in academic research: efficiently extracting and synthesizing knowledge from large collections of AI/NLP papers. By combining **domain-specific fine-tuning** with **retrieval-augmented generation**, PaperMind achieves more accurate and grounded answers compared to vanilla LLMs.

### Key Features

- 🔍 **Bilingual Support**: Handles both English and Chinese queries
- 📄 **Grounded Answers**: Every response is backed by retrieved paper evidence
- 🎓 **Domain Expertise**: Fine-tuned specifically on AI/NLP academic literature
- 🚀 **Production Ready**: Clean Gradio web interface with source attribution

---

## Architecture

User Query
│
▼
GTE-Chinese-Large Encoder
│
▼
FAISS Vector Index (1,896 chunks from 90+ PDFs)
│  Top-3 most relevant chunks
▼
Context + Query Prompt Assembly
│
▼
Qwen2.5-7B-Instruct + QLoRA Adapter (4-bit)
│
▼
Final Answer with Source Attribution



---

## Dataset

| Source | Description | Count | Language |
|--------|-------------|-------|----------|
| [Qasper](https://huggingface.co/datasets/allenai/qasper) | Expert-annotated QA from NLP papers | 2,745 | English |
| DeepSeek-Generated | GPT-generated QA from arXiv LLM abstracts | 2,635 | Chinese |
| **Total** | **Bilingual academic QA dataset** | **5,380** | **EN + ZH** |

### RAG Knowledge Base

- **90+ PDF papers** from arXiv and Semantic Scholar
- Topics: LLMs, RAG, Instruction Tuning, RLHF, Chain-of-Thought, Reasoning
- **1,896 text chunks** (500 words/chunk, 50-word overlap)
- Indexed with **FAISS IndexFlatIP** for cosine similarity search

---

## Training

### QLoRA Configuration

| Hyperparameter | Value |
|----------------|-------|
| Base Model | Qwen2.5-7B-Instruct |
| Quantization | 4-bit NF4 (double quantization) |
| LoRA Rank (r) | 16 |
| LoRA Alpha | 32 |
| LoRA Dropout | 0.05 |
| Target Modules | q/k/v/o/gate/up/down_proj |
| Trainable Parameters | 40.4M / 7.66B (0.53%) |

### Training Setup

| Parameter | Value |
|-----------|-------|
| Epochs | 3 |
| Effective Batch Size | 16 (4 × grad_accum 4) |
| Learning Rate | 2e-4 |
| LR Scheduler | Cosine with warmup |
| Max Sequence Length | 2048 |
| Hardware | NVIDIA RTX 4090 24GB |
| Training Time | ~35 minutes |

### Training Progress

| Step | Loss | Token Accuracy |
|------|------|----------------|
| 10 | 3.23 | 43.8% |
| 300 | 2.11 | 56.6% |
| 700 | 1.65 | 68.2% |
| 1011 | 1.40 | 77.1% |

---

## Quick Start

### 1. Install Dependencies

```bash
pip install torch==2.1.0 transformers peft trl bitsandbytes
pip install faiss-gpu sentence-transformers gradio langchain
2. Download Models

from modelscope import snapshot_download
snapshot_download('Qwen/Qwen2.5-7B-Instruct', cache_dir='./models')
snapshot_download('iic/nlp_gte_sentence-embedding_chinese-large', cache_dir='./models')
3. Prepare Data

python scripts/download_papers.py    # Fetch papers from Semantic Scholar
python scripts/parse_pdfs.py         # Extract and chunk PDF text
python scripts/process_qasper.py     # Process Qasper dataset
python scripts/generate_zh_qa.py     # Generate Chinese QA via DeepSeek API
4. Fine-tune

python scripts/train.py
5. Launch Demo

python scripts/app.py
# Open http://localhost:7860
Project Structure

PaperMind/
├── scripts/
│   ├── app.py                  # Gradio web demo
│   ├── train.py                # QLoRA fine-tuning
│   ├── rag_system.py           # RAG inference pipeline
│   ├── download_papers.py      # Semantic Scholar API crawler
│   ├── parse_pdfs.py           # PDF text extraction and chunking
│   ├── process_qasper.py       # Qasper dataset processing
│   ├── generate_zh_qa.py       # DeepSeek-based QA generation
│   └── prepare_data.py         # Dataset merging and formatting
├── data/
│   ├── raw_qa/
│   │   ├── qasper_qa.jsonl     # English QA (2,745 pairs)
│   │   └── chinese_qa.jsonl    # Chinese QA (2,635 pairs)
│   ├── train/
│   │   └── train.jsonl         # Merged training set (5,380 pairs)
│   ├── papers_meta.json        # Paper metadata (530 papers)
│   └── papers_fulltext.jsonl   # Chunked paper corpus (1,896 chunks)
├── train_config.yaml           # Training hyperparameters
└── README.md
Tech Stack
Component	Technology
Base LLM	Qwen2.5-7B-Instruct
Fine-tuning	QLoRA (PEFT + bitsandbytes)
Embedding Model	GTE-Chinese-Large
Vector Database	FAISS
Training Framework	HuggingFace Transformers + TRL
Web Interface	Gradio
Data Sources	Semantic Scholar API + DeepSeek API
License
MIT License
