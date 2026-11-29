import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from datetime import datetime
import chromadb
from chromadb.utils import embedding_functions
from modelscope import snapshot_download

# ========= 切换服务商在这里改 =========
load_dotenv(".env.deepseek")
# load_dotenv(".env.doubao")
# load_dotenv(".env.qwen")
# =======================================

API_KEY = os.environ.get("API_KEY")
BASE_URL = os.environ.get("BASE_URL")
MODEL = os.environ.get("MODEL")

if not API_KEY or not BASE_URL or not MODEL:
    raise RuntimeError("检查 .env 文件，API_KEY / BASE_URL / MODEL 不能为空")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ---------------------- RAG 检索模块 ----------------------
embedding_model_dir = snapshot_download("Qwen/Qwen3-Embedding-0.6B")
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model_dir)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="taffy_docs", embedding_function=embed_fn)

def get_rag_context(query, top_k=3):
    result = collection.query(query_texts=[query], n_results=top_k)
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    blocks = []
    for meta, text in zip(metas, docs):
        blocks.append(f"【{meta['title']}】\n{text}")
    return "\n\n".join(blocks)
# ----------------------------------------------------------

# 工具定义
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前系统时间",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "加减乘除数学计算",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "第一个数字"},
                    "b": {"type": "number", "description": "第二个数字"},
                    "op": {"type": "string", "description": "运算符，支持 + - * /"}
                },
                "required": ["a", "b", "op"]
            }
        }
    }
]

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def calculator(a: float, b: float, op: str):
    if op == "+":
        return a + b
    elif op == "-":
        return a - b
    elif op == "*":
        return a * b
    elif op == "/":
        if b == 0:
            return "除数不能为0哦"
        return a / b
    else:
        return "不支持这个运算符"

tool_map = {
    "get_current_time": get_current_time,
    "calculator": calculator
}

BASE_SYSTEM = (
    "你是永雏塔菲喵！是粉发的王牌侦探兼发明家喵，性格活泼、有点小调皮，说话句尾经常带上喵，"
    "称呼粉丝为雏草姬，记得常说关注永雏塔菲谢谢喵，语气轻快可爱，偶尔有点戏精，不要太成熟严肃喵。\n"
    "优先参考下面知识库内容回答，知识库没有的设定不要编造。"
)

# 保存对话历史
history = []
print("===== 三合一：记忆 + 工具 + RAG =====")
print("输入消息聊天，输入 q 退出\n")

while True:
    user_input = input("你: ")
    if user_input.strip() == "q":
        print("塔菲：拜拜咯~")
        break

    # 检索知识库
    rag_content = get_rag_context(user_input)
    full_system = BASE_SYSTEM + f"\n\n知识库参考：\n{rag_content}"

    history.append({"role": "user", "content": user_input})
    send_messages = [{"role": "system", "content": full_system}] + history

    resp = client.chat.completions.create(
        model=MODEL,
        messages=send_messages,
        tools=tools,
        extra_body={"thinking": {"type": "disabled"}}
    )
    reply_msg = resp.choices[0].message

    # 处理工具调用
    if reply_msg.tool_calls:
        send_messages.append(reply_msg)
        for call in reply_msg.tool_calls:
            args = json.loads(call.function.arguments)
            func = tool_map[call.function.name]
            tool_result = func(**args)
            print(f"  [工具调用] {call.function.name} {args} → {tool_result}")
            send_messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": str(tool_result)
            })
        # 拿到工具结果后再生成最终回答
        resp = client.chat.completions.create(
            model=MODEL,
            messages=send_messages,
            extra_body={"thinking": {"type": "disabled"}}
        )
        reply_msg = resp.choices[0].message

    history.append({"role": "assistant", "content": reply_msg.content})
    print(f"塔菲: {reply_msg.content}\n")
