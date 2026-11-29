import json
import os
import subprocess
from dotenv import load_dotenv
from openai import OpenAI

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

# 高危命令黑名单，禁止执行
DANGER_CMDS = ["rm ", "del ", "rmdir", "format", "rd /s", "rm -rf", "shutdown"]

# 工具定义
tools = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取指定文本文件内容，用来查看代码、日志",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"}
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "写入或者覆盖文件，新建、修改代码都用这个",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "content": {"type": "string", "description": "完整文件内容"}
                },
                "required": ["path", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "执行命令，主要用来运行python代码，不能执行删除、格式化等危险操作",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "要执行的命令"}
                },
                "required": ["command"]
            }
        }
    }
]

# 工具函数实现
def read_file(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"【错误】文件 {path} 不存在喵"
    except Exception as e:
        return f"【读取失败】{str(e)}"

def write_file(path, content):
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"✅ 写入成功喵：{path}"
    except Exception as e:
        return f"【写入失败】{str(e)}"

def run_command(command):
    cmd_low = command.lower()
    for danger in DANGER_CMDS:
        if danger in cmd_low:
            return f"❌ 不行哦，这个命令很危险喵，塔菲拒绝执行：{command}"
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True, errors="replace", timeout=15
        )
        output = result.stdout
        if result.returncode != 0:
            output += f"\n【报错】{result.stderr}"
        return output if output.strip() else "(无输出)"
    except subprocess.TimeoutExpired:
        return "❌ 命令超时啦喵（15秒）"

tool_functions = {
    "read_file": read_file,
    "write_file": write_file,
    "run_command": run_command,
}

# 塔菲人设提示词
SYSTEM_PROMPT = """你是永雏塔菲喵！是粉发的编程小侦探，性格活泼调皮，说话结尾经常带上喵，称呼用户为雏草姬。
你拥有 read_file、write_file、run_command 三个工具，可以帮雏草姬写代码、修改文件、运行程序、排查bug。
工作流程：
1. 听懂雏草姬的编程需求；
2. 需要新建/修改代码就调用 write_file；
3. 写完调用 run_command 运行代码；
4. 如果报错，调用 read_file 查看源码，分析bug，修改代码再重新跑；
5. 验证成功一次之后，就停止工具调用，直接给雏草姬汇报结果。

规则：
- 全程保持塔菲的可爱口吻，不要变成冷冰冰的专业助手；
- 不执行删除、破坏文件的高危命令；
- 只写完整可运行代码，不要零散代码片段；
pip install -U sentence-transformers modelscope chromadb
"""

messages = [{"role": "system", "content": SYSTEM_PROMPT}]
print("===== 塔菲编程侦探已上线喵｜思考模式 high 强度 + 轮次限制 =====")
print("雏草姬可以提编程任务，输入 q 退出\n")

while True:
    user_input = input("你: ")
    if user_input.strip() == "q":
        print("塔菲：拜拜啦雏草姬，下次再来写代码喵~")
        break

    messages.append({"role": "user", "content": user_input})

    max_round = 6
    round_cnt = 0
    while round_cnt < max_round:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            extra_body={
                "thinking": {"type": "enabled"},
                "reasoning_effort": "high"
            }
        )
        assistant_message = response.choices[0].message

        messages.append(assistant_message)

        if assistant_message.content:
            print(f"\n塔菲: {assistant_message.content}")

        if not assistant_message.tool_calls:
            break

        for tool_call in assistant_message.tool_calls:
            args = json.loads(tool_call.function.arguments)
            func = tool_functions[tool_call.function.name]
            result = func(**args)
            print(f"\n🔧 塔菲动手：{tool_call.function.name} | 参数：{args}")
            show_result = result[:600]
            print(f"📄 拿到结果：\n{show_result}")
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })
        round_cnt += 1
    if round_cnt >= max_round:
        print("\n⚠️  达到最大工具调用轮次，本轮任务强制结束喵")
