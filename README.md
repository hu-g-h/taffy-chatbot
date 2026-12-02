# 🐱 塔菲编程侦探 Taffy Chatbot
永雏塔菲人设的大模型 Agent，支持工具调用、RAG 检索增强问答，附带拓展 Gradio 网页界面。

> 项目基于 DeepSeek API 开发，原生手写 RAG，不依赖 LangChain，适合学习大模型工具调用、向量检索。

## ✨ 功能清单
1. **基础对话**：塔菲可爱人设对话
2. **工具调用（Agent）**
   - 获取当前时间
   - 计算器，支持四则运算
3. **RAG 检索问答**
   - 使用 Qwen3-Embedding-0.6B 做向量化
   - ChromaDB 向量库存储文档
   - 提问时自动检索相关文档作为参考资料，减少幻觉
4. **拓展可视化界面**：Gradio 网页聊天版（`webui_taffy.py`）
5. **防死循环**：内置最大思考轮次限制，避免工具无限递归调用

## 📁 文件说明

├── agent.py                # 命令行版 Agent（工具调用 + RAG）
├── chatbot_v2.py           # 基础聊天机器人
├── build_index.py          # 原生numpy版本：构建向量索引
├── build_index_chroma.py   # ChromaDB版本：构建向量库
├── rag_chatbot.py          # 纯RAG问答机器人
├── webui_taffy.py          # 【拓展】Gradio网页版，带聊天界面
├── .gitignore              # Git忽略配置
├── .env.example            # 密钥模板（无真实Key）
└── chroma_db/              # Chroma向量库（git忽略）

## 🧰 环境依赖

pip install openai python-dotenv sentence-transformers modelscope chromadb gradio

## ⚙️ 配置方法
1. 复制 `.env.example`，新建 `.env.deepseek`
2. 填入你的 `API_KEY`、`BASE_URL`、`MODEL`

API_KEY=你的key
BASE_URL=https://api.deepseek.com
MODEL=deepseek-chat

3. 优先运行 `build_index_chroma.py` 导入文档，生成向量库
4. 启动程序：

# 命令行Agent
python agent.py

# 网页版（拓展功能）
python webui_taffy.py

网页打开：`http://127.0.0.1:7860`

## 📌 测试示例
- 现在几点了
- 计算 123 * 456
- 【RAG问题】向知识库里面的内容提问

## 📝 拓展说明
可视化界面对比了三种方案：
- Flask+原生HTML：自由度最高，但前端工作量大，偏离RAG学习主线
- Streamlit：适合数据图表展示，对话交互体验一般
- Gradio：纯Python快速搭建聊天页面，无需写前端，适合本项目作为拓展演示

## ⚠️ 注意事项
- `.env.*` 密钥文件不会上传到仓库，只上传模板 `.env.example`
- 向量库缓存、Python缓存文件已加入gitignore
