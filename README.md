# PaperMind

Academic Paper Q&A System powered by Qwen2.5-7B + RAG + QLoRA.

## Overview

PaperMind is an intelligent Q&A system for AI/NLP academic papers combining:
- **QLoRA Fine-tuning**: Fine-tuned Qwen2.5-7B-Instruct on 5,380 academic Q&A pairs
- **RAG**: Retrieves relevant chunks from 90+ LLM papers via FAISS vector search
- **Gradio Web Demo**: Interactive web interface for paper Q&A

## Architecture

User Question -> GTE Embedding -> FAISS Search -> Retrieved Context -> Qwen2.5-7B (QLoRA) -> Answer

## Dataset

| Source | Count | Language |
|--------|-------|----------|
| Qasper (NLP paper QA) | 2,745 | English |
| DeepSeek Generated | 2,635 | Chinese |
| Total | 5,380 | Bilingual |

## Fine-tuning Details

| Parameter | Value |
|-----------|-------|
| Base Model | Qwen2.5-7B-Instruct |
| Method | QLoRA (4-bit) |
| LoRA Rank | 16 |
| Epochs | 3 |
| Final Loss | 1.40 |

## Quick Start

pip install torch transformers peft trl bitsandbytes faiss-gpu gradio

python scripts/app.py

## Tech Stack

Qwen2.5-7B + QLoRA + FAISS + GTE-Chinese-Large + Gradio
