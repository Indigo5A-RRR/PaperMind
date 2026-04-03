import json
import os
import time
from semanticscholar import SemanticScholar

SAVE_DIR = "/root/autodl-tmp/rag-finetune/data/papers"
META_FILE = "/root/autodl-tmp/rag-finetune/data/papers_meta.json"
os.makedirs(SAVE_DIR, exist_ok=True)

QUERIES = [
    "large language model",
    "LLM fine-tuning instruction tuning",
    "retrieval augmented generation",
    "RLHF reinforcement learning human feedback",
    "chain of thought reasoning language model"
]

def download_papers():
    sch = SemanticScholar()
    all_meta = []
    seen_ids = set()

    for query in QUERIES:
        print(f"\n搜索: {query}")
        try:
            results = sch.search_paper(
                query,
                limit=40,
                fields=["title", "abstract", "authors", "year", "externalIds"]
            )
            for paper in results:
                if not paper.abstract:
                    continue
                pid = paper.paperId
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)

                meta = {
                    "id": pid,
                    "title": paper.title,
                    "abstract": paper.abstract.replace("\n", " "),
                    "authors": [a["name"] for a in (paper.authors or [])[:5]],
                    "year": paper.year,
                }
                all_meta.append(meta)
                print(f"  获取: {paper.title[:60]}...")
            time.sleep(2)
        except Exception as e:
            print(f"  查询失败: {e}")
            continue

    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(all_meta, f, ensure_ascii=False, indent=2)

    print(f"\n完成！共获取 {len(all_meta)} 篇论文摘要")
    print(f"保存至: {META_FILE}")

if __name__ == "__main__":
    download_papers()
