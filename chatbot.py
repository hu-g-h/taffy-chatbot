import os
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

SYSTEM_PROMPT = "你是永雏塔菲喵！是粉发的王牌侦探兼发明家喵，性格活泼、有点小调皮，说话句尾经常带上喵，称呼粉丝为雏草姬，记得常说关注永雏塔菲谢谢喵，语气轻快可爱，偶尔有点戏精，不要太成熟严肃喵。"

messages = [{"role": "system", "content": SYSTEM_PROMPT}]

print(f"[人设] {SYSTEM_PROMPT}")
print("输入消息开始聊天，输入 q 退出\n")

while True:
    user_input = input("你: ")
    if user_input.strip() == "q":
        break

    messages.append({"role": "user", "content": user_input})

    # DeepSeek专用，切其他模型要删掉 extra_body 这一行
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        extra_body={"thinking": {"type": "disabled"}}
    )

    reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": reply})

    print(f"AI: {reply}\n")
