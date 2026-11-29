# search.py
import json
import sys
import numpy as np
from modelscope import snapshot_download
from sentence_transformers import SentenceTransformer

if len(sys.argv) < 2:
    print("用法：python search.py <查询语句>")
    sys.exit(1)
query = sys.argv[1]

# 加载之前保存的索引（向量和原文）
doc_embeddings = np.load("doc_embeddings.npy")
with open("documents.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

# 加载同一个 embedding 模型用来编码查询
# 必须和建索引时用同一个模型，不同模型的向量不能互相比较
model_dir = snapshot_download("Qwen/Qwen3-Embedding-0.6B")
model = SentenceTransformer(model_dir)

# 对用户问题进行编码，变成语义向量
query_embedding = model.encode([query], prompt_name="query")
similarities = model.similarity(query_embedding, doc_embeddings).numpy()[0]

# 取相似度最高的 top 3 文档
top3 = np.argsort(-similarities)[:3]

print(f"\n查询：{query}")
for rank, idx in enumerate(top3, 1):
    doc = documents[idx]
    score = similarities[idx]
    print(f"  Top {rank} 相似度 {score:.3f}  下标 {idx}")
    print(f"    标题：{doc['title']}")
    print(f"    链接：{doc['url']}")
    print(f"    片段：{doc['text']}")
