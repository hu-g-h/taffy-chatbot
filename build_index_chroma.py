# build_index_chroma.py
import chromadb
from chromadb.utils import embedding_functions
from modelscope import snapshot_download

# 复用已经下载好的模型
model_dir = snapshot_download("Qwen/Qwen3-Embedding-0.6B")
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=model_dir,
)

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="taffy_docs",
    embedding_function=embed_fn,
    configuration={"hnsw": {"space": "cosine"}},
)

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

collection.add(
    documents=[d["text"] for d in documents],
    metadatas=[{"title": d["title"], "url": d["url"]} for d in documents],
    ids=[f"doc-{i}" for i in range(len(documents))],
)

print(f"写入完成，集合大小：{collection.count()}")
