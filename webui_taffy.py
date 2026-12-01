import os
import json
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
from datetime import datetime
import chromadb
from sentence_transformers import SentenceTransformer
from modelscope import snapshot_download

# 加载配置，和你agent.py保持一致
load_dotenv(".env.deepseek")
API_KEY = os.environ.get("API_KEY")
BASE_URL = os.environ.get("BASE_URL")
MODEL = os.environ.get("MODEL")

if not API_KEY or not BASE_URL or not MODEL:
    raise RuntimeError("检查 .env.deepseek 配置文件")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ---------------------- 工具函数 ----------------------
def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def calculator(expr: str):
    try:
        return str(eval(expr))
    except Exception as e:
        return f"计算出错：{str(e)}"

# ✅ 修复：严格标准tools结构，两个工具都包裹在function里面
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
            "description": "数学四则运算",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string", "description": "数学表达式"}
                },
                "required": ["expr"]
            }
        }
    }
]

# ---------------------- RAG 检索部分 ----------------------
model_dir = snapshot_download("Qwen/Qwen3-Embedding-0.6B")
emb_model = SentenceTransformer(model_dir)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="taffy_knowledge")

def rag_search(query, top_n=3):
    emb = emb_model.encode(query)
    res = collection.query(
        query_embeddings=[emb],
        n_results=top_n
    )
    docs = res["documents"][0]
    return "\n".join(docs)

# ---------------------- Agent主循环 ----------------------
SYSTEM_PROMPT = "你是永雏塔菲喵！是粉发的王牌侦探兼发明家喵，性格活泼、有点小调皮，说话句尾经常带上喵，称呼粉丝为雏草姬，记得常说关注永雏塔菲谢谢喵，语气轻快可爱，偶尔有点戏精，不要太成熟严肃喵。"
MAX_ROUND = 6

def agent_reply(user_msg, history):
    messages = [{"role":"system", "content":SYSTEM_PROMPT}]
    # 拼接历史对话
    for item in history:
        messages.append(item)

    rag_context = rag_search(user_msg)
    user_full_prompt = f"参考资料：\n{rag_context}\n用户问题：{user_msg}"
    messages.append({"role":"user", "content":user_full_prompt})

    round_count = 0
    final_answer = ""
    while round_count < MAX_ROUND:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            temperature=0.7
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            final_answer = msg.content
            break
        # 处理工具调用
        for tool_call in msg.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            if name == "get_current_time":
                ret = get_current_time()
            elif name == "calculator":
                ret = calculator(args["expr"])
            else:
                ret = "未知工具"
            messages.append(msg)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": ret
            })
        round_count += 1
    if final_answer == "":
        final_answer = "思考轮次已经达到上限，本次回答结束喵"

    history.append({"role":"user", "content": user_msg})
    history.append({"role":"assistant", "content": final_answer})
    return history

# ---------------------- Gradio界面 ----------------------
with gr.Blocks(title="塔菲RAG Agent") as demo:
    gr.Markdown("# 🐱 塔菲编程侦探｜RAG+工具调用Agent（拓展可视化界面）")
    chatbot = gr.Chatbot(height=550)
    msg_box = gr.Textbox(label="输入你的问题")
    clear_btn = gr.Button("清空对话")

    msg_box.submit(agent_reply, [msg_box, chatbot], [chatbot])
    clear_btn.click(lambda: [], None, chatbot, queue=False)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
