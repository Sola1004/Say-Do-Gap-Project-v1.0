import os
from openai import OpenAI  # 现在的 DeepSeek、OpenAI 以及很多兼容接口都用这个标准库
# 如果你用 Google 官方库，可以单独为 Gemini 引入，或者通过 OpenAI 兼容层/统一封装


class BaseLLMClient:
    """大模型调用抽象基类/统一接口"""

    def generate(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError


class DeepSeekClient(BaseLLMClient):
    """DeepSeek 模型调用封装（兼容 OpenAI 格式）"""

    def __init__(self, api_key: str = None, model_name: str = "deepseek-chat"):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.model_name = model_name
        # DeepSeek 兼容 OpenAI 的 API 基础路径
        self.client = OpenAI(
            api_key=self.api_key, base_url="https://api.deepseek.com"
        )

    def generate(self, prompt: str, system_prompt: str = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model_name, messages=messages, stream=False
        )
        return response.choices[0].message.content


class GeminiClient(BaseLLMClient):
    """Gemini 模型调用封装"""

    def __init__(self, api_key: str = None, model_name: str = "gemini-2.5-pro"):  # 示例版本
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model_name = model_name
        # 如果你用的是 google-genai 官方库在这里初始化
        # 也可以通过配置 OpenAI 兼容端点来统一
        pass

    def generate(self, prompt: str, system_prompt: str = None) -> str:
        # 伪代码/实际你的 Gemini 调用逻辑
        # 如果把 system_prompt 合并在内，或者用 Gemini 的 system_instruction
        full_prompt = (
            f"System: {system_prompt}\nUser: {prompt}"
            if system_prompt
            else prompt
        )
        # TODO: 接入你的 Gemini API 调用代码
        return f"[Gemini Mock 回复]: 收到你的 Prompt"


class LLMFactory:
    """工厂类：根据配置动态创建对应的模型客户端"""

    @staticmethod
    def create_client(provider: str, **kwargs) -> BaseLLMClient:
        provider = provider.lower()
        if provider == "deepseek":
            return DeepSeekClient(**kwargs)
        elif provider == "gemini":
            return GeminiClient(**kwargs)
        else:
            raise ValueError(f"不支持的模型提供商: {provider}")



# from llm_client import LLMFactory

# # 1. 比如在 config.py 或者是运行参数里配置你想用哪个模型
# # 想用 DeepSeek 就传 "deepseek"，想用 Gemini 就传 "gemini"
# CURRENT_PROVIDER = "deepseek"

# # 2. 一键实例化
# llm = LLMFactory.create_client(
#     provider=CURRENT_PROVIDER, model_name="deepseek-chat"
# )

# # 3. 统一的调用姿势
# response = llm.generate(
#     prompt="请帮我分析以下基金经理的文本情绪偏离度...",
#     system_prompt="你是一个精通中国资本市场的金融量化研究员。",
# )

# print(response)