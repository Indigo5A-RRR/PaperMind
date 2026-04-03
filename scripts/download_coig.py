import json
import os
from datasets import load_dataset

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
OUTPUT = "/root/autodl-tmp/rag-finetune/data/raw_qa/coig_qa.jsonl"
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

def main():
    print("下载 COIG-CQIA 数据集...")
    ds = load_dataset("BAAI/COIG-CQIA", "exam", split="train")
    count = 0
    with open(OUTPUT, "w", encoding="utf-8") as f:
        for item in ds:
            if not item.get("output") or len(item["output"]) < 20:
                continue
            f.write(json.dumps({
                "instruction": item["instruction"],
                "input": item.get("input", ""),
                "output": item["output"],
                "source": "coig_cqia"
            }, ensure_ascii=False) + "\n")
            count += 1
    print(f"完成！共 {count} 条数据")

if __name__ == "__main__":
    main()
