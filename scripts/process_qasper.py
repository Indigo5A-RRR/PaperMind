from datasets import load_dataset
import json
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
OUTPUT_FILE = "/root/autodl-tmp/rag-finetune/data/raw_qa/qasper_qa.jsonl"
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

def process_qasper():
    print("加载 qasper 数据集...")
    dataset = load_dataset("allenai/qasper")
    results = []
    for split in ["train", "validation"]:
        for item in dataset[split]:
            title = item["title"]
            qas = item["qas"]
            questions = qas["question"]
            answers_list = qas["answers"]
            for question, answers in zip(questions, answers_list):
                best_answer = None
                for ans in answers["answer"]:
                    if ans["unanswerable"]:
                        continue
                    if ans["free_form_answer"]:
                        best_answer = ans["free_form_answer"]
                        break
                    elif ans["extractive_spans"]:
                        best_answer = " ".join(ans["extractive_spans"])
                        break
                if not best_answer:
                    continue
                results.append({
                    "instruction": f"Based on the paper titled '{title}', answer the following question.",
                    "input": question,
                    "output": best_answer,
                    "source": "qasper"
                })
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"完成！共处理 {len(results)} 条问答")

if __name__ == "__main__":
    process_qasper()
