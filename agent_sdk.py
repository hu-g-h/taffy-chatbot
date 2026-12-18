import os                                   # 读环境变量，.env 里的 API Key 靠它
from dotenv import load_dotenv              # 把 .env 文件里的键值加载进 os.environ
from datetime import datetime
from pydantic_ai import Agent               # SDK 的主角：一个 Agent 实例 = 一套指令 + 一组工具
from pydantic_ai.models.openai import OpenAIChatModel   # 走 OpenAI 兼容协议，DeepSeek 属于这一类
from pydantic_ai.providers.deepseek import DeepSeekProvider  # 指定服务商，负责 base_url 和鉴权
import subprocess          # 跑系统命令用，跟 agent.py 一样
from pydantic_ai.capabilities import Hooks   # 钩子容器类
import logfire   # OTel 自动埋点包，替代手写 hooks



load_dotenv(".env.deepseek")                # 和你原来 agent.py 用的是同一个文件
API_KEY = os.environ.get("API_KEY")         # 取 Key，下面直接交给 Provider

# 配置 logfire：send_to_logfire=False 表示只打本地终端，不上传云端
logfire.configure(send_to_logfire=False)
# 给所有 Pydantic AI Agent 自动埋点：模型调用、工具调用都会收成 span
logfire.instrument_pydantic_ai()


# 两行合起来 = 手写版里的 OpenAI(api_key=..., base_url=...)
# 只是这里拆成「模型名」和「服务商」两块，换模型时只改这两行
model = OpenAIChatModel(
    "deepseek-flash",                       # 模型名，换成 deepseek-chat 也行
    provider=DeepSeekProvider(api_key=API_KEY),
)

# 高危命令黑名单，跟手写版第 23 行一模一样
# 这是最后一道保险：就算模型被 prompt 诱导，也在本地这一层拦下来
DANGER_CMDS = ["rm ", "del ", "rmdir", "format", "rd /s", "rm -rf", "shutdown"]

# 钩子容器：把要挂的钩子函数都注册到这里
hooks = Hooks()

# # 工具执行前触发：tool_def.name=工具名，args=模型决定的参数字典
# @hooks.on.before_tool_execute
# async def log_tool_call(ctx, *, call, tool_def, args):
#     print(f"[tool] 调用 {tool_def.name}，参数 {args}")
#     return args   # 原样返回 args，不改参数
#
# # 每次模型请求返回后触发：从 response.usage 取本轮 token 用量
# @hooks.on.after_model_request
# async def log_usage(ctx, *, request_context, response):
#     usage = response.usage
#     print(f"[usage] 输入 {usage.input_tokens} tokens，输出 {usage.output_tokens} tokens")
#     return response   # 钩子要把 response 原样返回去


# instructions 就是手写版里的 SYSTEM_PROMPT，
# SDK 会自动把它放到上下文最前面，不需要你手动塞进 messages
agent = Agent(
    model,
    instructions="你是永雏塔菲喵，粉发编程小侦探，说话结尾经常带喵，称呼用户为雏草姬，回答保持可爱口吻。",
    capabilities=[hooks],   # 把钩子交给 Agent
)


# 装饰器一挂，这个函数就成了模型可调用的工具
# tool_plain = 「不需要访问运行上下文」的简单工具，先学这个
@agent.tool_plain
def get_current_time() -> str:
    """获取当前的日期和时间。

    模型的工具列表里会显示这段文字，它靠这个判断什么时候该调用你。
    """
    # 返回值会自动被包成 message 回填给模型，你不需要手动构造 tool 消息
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@agent.tool_plain
def read_file(path: str) -> str:
    """读取指定文本文件内容，用来查看代码、日志喵。"""
    # path: str 这个类型标注，SDK 会自动转成 JSON Schema 的 "path": {"type": "string"}
    # 也就是说手写版第 26-70 行那三大坨 Schema，现在全靠标注和 docstring 生成
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        # 出错也把信息返回给模型，让它自己决定下一步（这一点和你原版一样）
        return f"【错误】文件 {path} 不存在喵"
    except Exception as e:
        return f"【读取失败】{str(e)}"

@agent.tool_plain
def write_file(path: str, content: str) -> str:
    """写入或者覆盖文件，新建、修改代码都用这个喵。"""
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"✅ 写入成功喵：{path}"
    except Exception as e:
        return f"【写入失败】{str(e)}"

@agent.tool_plain
def run_command(command: str) -> str:
    """执行命令，主要用来运行 python 代码，不能执行删除、格式化等危险操作喵。"""
    # 先把命令转小写，再逐个检查黑名单里有没有命中
    # 注意：这层检查必须在本地做，不能指望模型自觉，这是安全边界
    cmd_low = command.lower()
    for danger in DANGER_CMDS:
        if danger in cmd_low:
            return f"❌ 不行哦，这个命令很危险喵，塔菲拒绝执行：{command}"

    try:
        # shell=True：让系统 shell 解释命令；capture_output=True：接住输出
        # timeout=15：卡死 15 秒就杀掉，防止一条死命令把整个 Agent 挂住
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True,
            errors="replace", timeout=15
        )
        output = result.stdout
        # returncode 不为 0 说明命令报错，把 stderr 也拼回去给模型看
        if result.returncode != 0:
            output += f"\n【报错】{result.stderr}"
        return output if output.strip() else "(无输出)"
    except subprocess.TimeoutExpired:
        return "❌ 命令超时啦喵（15秒）"


# 手写版这里是一整个内层 while：发请求、查 tool_calls、执行、回填
# SDK 版只要这一行，内部替你跑完那一圈
# result = agent.run_sync("帮我运行一下 hello.py，看看输出是什么喵")

# result.output 才是模型给你的最终文本
# result.all_messages() 是完整的消息历史，后面做多轮要用到
# print(result.output)

# new_messages() 只返回「这一轮新产生的消息」，
# 里面有 user 提问 → 模型的 tool_call → 工具返回值 → 模型总结，一共 4 条
# for msg in result.new_messages():
#     print(msg)

# ========= 外层循环：对应手写版最外面那个 while True =========
# 内层「调工具→执行→回填」的循环 SDK 已经包了，这里只管收用户输入
# 存历史消息，对应手写版的 messages 列表
# 初始是空的，每跑完一轮就把新消息追加进去
message_history = []
while True:
    # input() 等你在终端敲问题；输 q 退出，和手写版一致
    user_input = input("雏草姬：").strip()
    if user_input == "q":
        print("塔菲：拜拜啦雏草姬，下次再来写代码喵~")
        break

    # message_history=...：把之前攒下的对话一起发给模型，它才有记忆
    # message_history 要放第一个参数（用户问题）后面，关键词传
    result = agent.run_sync(user_input, message_history=message_history)

    # 把这一轮新产生的消息追加进历史，下一轮接着用
    # all_messages() 是完整消息列表，append 会把列表整体展开加进去
    message_history.extend(result.all_messages())

    # output 是模型最终回答，直接打印
    print(f"塔菲：{result.output}")
