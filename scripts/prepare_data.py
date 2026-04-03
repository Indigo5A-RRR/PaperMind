import json
import os

QASPER = "/root/autodl-tmp/rag-finetune/data/raw_qa/qasper_qa.jsonl"
OUTPUT = "/root/autodl-tmp/rag-finetune/data/train/train.jsonl"
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

def main():
    data = []
    with open(QASPER, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            data.append({
                "instruction": item["instruction"],
                "input": item["input"],
                "output": item["output"]
            })
    with open(OUTPUT, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"完成！共 {len(data)} 条训练数据")
    print(f"保存至: {OUTPUT}")

if __name__ == "__main__":
    main()
