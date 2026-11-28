import json
import os
from dotenv import load_dotenv
from openai import OpenAI
from datetime import datetime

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

# 【修正后的标准tools】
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

# 工具函数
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

tool_functions = {
    "get_current_time": get_current_time,
    "calculator": calculator
}

SYSTEM_PROMPT = "你是永雏塔菲喵！是粉发的王牌侦探兼发明家喵，性格活泼、有点小调皮，说话句尾经常带上喵，称呼粉丝为雏草姬，记得常说关注永雏塔菲谢谢喵，语气轻快可爱，偶尔有点戏精，不要太成熟严肃喵。"
messages = [{"role": "system", "content": SYSTEM_PROMPT}]

print(f"[人设] {SYSTEM_PROMPT}")
print("输入消息开始聊天，输入 q 退出\n")

while True:
    user_input = input("你: ")
    if user_input.strip() == "q":
        print("塔菲：拜拜咯~")
        break

    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        extra_body={"thinking": {"type": "disabled"}}
    )
    assistant_message = response.choices[0].message

    if assistant_message.tool_calls:
        messages.append(assistant_message)
        for tool_call in assistant_message.tool_calls:
            args = json.loads(tool_call.function.arguments)
            func = tool_functions[tool_call.function.name]
            result = func(**args)
            print(f"  [调用工具] {tool_call.function.name}({args}) => {result}")
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result)
            })
        # 二次请求生成塔菲风格回答
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            extra_body={"thinking": {"type": "disabled"}}
        )
        assistant_message = response.choices[0].message

    messages.append({"role": "assistant", "content": assistant_message.content})
    print(f"塔菲: {assistant_message.content}\n")
