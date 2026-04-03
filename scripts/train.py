import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset
import os

MODEL_PATH = "/root/autodl-tmp/models/Qwen/Qwen2.5-7B-Instruct"
DATA_PATH = "/root/autodl-tmp/rag-finetune/data/train/train.jsonl"
OUTPUT_DIR = "/root/autodl-tmp/rag-finetune/models/qwen-lora"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("加载tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print("加载模型（4bit量化）...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

print("配置LoRA...")
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

print("加载数据集...")
dataset = load_dataset("json", data_files=DATA_PATH, split="train")

def format_prompt(example):
    if example["input"]:
        text = f"### 指令:\n{example['instruction']}\n### 输入:\n{example['input']}\n### 回答:\n{example['output']}"
    else:
        text = f"### 指令:\n{example['instruction']}\n### 回答:\n{example['output']}"
    return {"text": text}

dataset = dataset.map(format_prompt)
print(f"训练数据: {len(dataset)} 条")

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    warmup_ratio=0.05,
    learning_rate=2e-4,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    optim="adamw_torch",
    dataset_text_field="text",
    max_length=2048,
    report_to="none"
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
)

print("开始训练！")
trainer.train()
trainer.save_model(OUTPUT_DIR + "/final")
print("训练完成！模型保存至:", OUTPUT_DIR + "/final")
