# build_index.py
import json
import numpy as np
from modelscope import snapshot_download
from sentence_transformers import SentenceTransformer

model_dir = snapshot_download("Qwen/Qwen3-Embedding-0.6B")
model = SentenceTransformer(model_dir)

# 改成塔菲的资料，代替产品文档
documents = [
    {
        "title": "永雏塔菲基础人设",
        "url": "taffy_info",
        "text": "永雏塔菲是B站虚拟主播，性格活泼调皮，喜欢说嗷呜，经常自称小恶魔，喜欢吃炸鸡。",
    },
    {
        "title": "塔菲害怕的东西",
        "url": "taffy_info",
        "text": "塔菲胆子很小，害怕黑暗，怕鬼，晚上不敢一个人待着。",
    },
    {
        "title": "塔菲口头禅",
        "url": "taffy_info",
        "text": "塔菲经常说嗷呜、嘿嘿，喜欢开玩笑捉弄人，但是不会真的害人。",
    },
    {
        "title": "塔菲爱好",
        "url": "taffy_info",
        "text": "塔菲喜欢打游戏、唱歌，直播的时候经常整活，很会和观众互动。",
    }
]

texts = [doc["text"] for doc in documents]
doc_embeddings = model.encode(texts)
print(f"文档数：{len(documents)}, 向量形状：{doc_embeddings.shape}")

np.save("doc_embeddings.npy", doc_embeddings)
with open("documents.json", "w", encoding="utf-8") as f:
    json.dump(documents, f, ensure_ascii=False, indent=2)
print("索引已保存到 doc_embeddings.npy 和 documents.json")
