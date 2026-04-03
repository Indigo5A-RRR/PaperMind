import json
import os
import time
from openai import OpenAI

API_KEY = "sk-7be34e50d48b455393d74e06cf6ccbcc"
META_FILE = "/root/autodl-tmp/rag-finetune/data/papers_meta.json"
OUTPUT_FILE = "/root/autodl-tmp/rag-finetune/data/raw_qa/chinese_qa.jsonl"
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")

def load_done_titles():
    done = set()
    if not os.path.exists(OUTPUT_FILE):
        return done
    with open(OUTPUT_FILE, encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                done.add(item.get('paper_title', ''))
            except:
                pass
    return done

def generate_qa(title, abstract):
    prompt = f'你是一个AI研究专家。根据以下论文摘要，生成5个高质量的中文问答对。\n\n论文标题：{title}\n论文摘要：{abstract[:600]}\n\n要求：\n1. 问题涵盖：研究动机、方法创新、实验结果、应用场景\n2. 答案准确完整，基于摘要内容\n3. 全程使用中文\n\n严格按JSON格式输出：\n[{{"question": "问题", "answer": "答案"}}]'
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{'role': 'user', 'content': prompt}],
        temperature=0.7,
        max_tokens=1500
    )
    content = resp.choices[0].message.content.strip()
    start = content.find('[')
    end = content.rfind(']') + 1
    return json.loads(content[start:end])

def main():
    with open(META_FILE, encoding='utf-8') as f:
        papers = json.load(f)
    done_titles = load_done_titles()
    remaining = [p for p in papers if p.get('title') not in done_titles]
    print(f'已完成: {len(done_titles)} 篇，剩余: {len(remaining)} 篇')
    count = 0
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
        for i, paper in enumerate(remaining):
            if not paper.get('abstract'):
                continue
            print(f'[{i+1}/{len(remaining)}] {paper["title"][:50]}...')
            try:
                qas = generate_qa(paper['title'], paper['abstract'])
                for qa in qas:
                    item = {
                        'instruction': qa['question'],
                        'input': '',
                        'output': qa['answer'],
                        'source': 'deepseek_generated',
                        'paper_title': paper['title']
                    }
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
                count += len(qas)
                time.sleep(0.5)
            except Exception as e:
                print(f'  失败: {e}')
                continue
    print(f'完成！本次新增 {count} 条中文问答')

if __name__ == '__main__':
    main()
