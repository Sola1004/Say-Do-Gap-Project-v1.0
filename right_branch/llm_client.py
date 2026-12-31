# -*- coding: utf-8 -*-
"""
统一大模型客户端封装：支持多 Key 自动轮询负载均衡 + 多模型降级 + 429 指数退避重试
"""
import os
import time
from typing import List, Optional
from google import genai
from google.genai import types
from openai import OpenAI
from config import settings
import threading

class BaseLLMClient:
    """大模型调用抽象基类/统一接口"""

    def generate(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError


class DeepSeekClient(BaseLLMClient):
    """DeepSeek 模型调用封装（兼容 OpenAI 格式）"""

    def __init__(self, api_key: str = None, model_name: str = "deepseek-chat"):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.model_name = model_name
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
    """Gemini 官方 SDK 工业级批量调用封装（3-Key 轮询池 + 429 自动退避 + 模型降级）"""

    def __init__(
        self,
        api_keys: Optional[List[str]] = None,
        model_name: Optional[str] = None,
    ):
        # 优先读取外部传入 -> settings.GEMINI_API_KEYS -> 环境变量
        raw_keys = (
            api_keys
            or getattr(settings, "GEMINI_API_KEYS", None)
            or [os.getenv("GEMINI_API_KEY", "")]
        )
        # 过滤空字符串与占位符
        self.api_keys = [
            k.strip()
            for k in raw_keys
            if k and k.strip() and "Your_API_KEY" not in k and "你的第" not in k
        ]
        if not self.api_keys:
            raise ValueError(
                "❌ 未检测到有效的 Gemini API Key！请在 config/settings.py 的 GEMINI_API_KEYS 中填入你的 3 个新 Key。"
            )

        self.clients = [genai.Client(api_key=k) for k in self.api_keys]
        self.current_key_idx = 0
        self._lock = threading.Lock()

        # 构建模型优先级队列
        primary = model_name or getattr(
            settings, "DEFAULT_MODEL", "models/gemini-2.5-flash"
        )
        fallbacks = getattr(settings, "FALLBACK_MODELS", [])
        self.models_to_try = [primary] + [
            m for m in fallbacks if m != primary
        ]
        print(
            f"🔑 [GeminiClient] 已初始化 {len(self.clients)} 个 API Key 轮询池，主模型: {primary}"
        )

    def _get_next_client(self):
        """线程安全的 Round-Robin 轮询获取下一个 Client"""
        with self._lock:
            idx = self.current_key_idx
            client = self.clients[idx]
            self.current_key_idx = (self.current_key_idx + 1) % len(self.clients)
        return idx + 1, client



    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: dict,
        max_retries_per_model: int = 2,
    ) -> str:
        """专用于结构化 JSON 提取的防弹级方法（带 Key 轮询 + 429 指数退避 + 模型降级）"""
        num_keys = len(self.clients)

        for model_idx, current_model in enumerate(self.models_to_try):
            # 每个模型至少把所有 Key 轮试一遍
            total_attempts = max(num_keys, max_retries_per_model)
            backoff_delay = 2.0

            for attempt in range(total_attempts):
                key_label, client = self._get_next_client()
                try:
                    response = client.models.generate_content(
                        model=current_model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            response_mime_type="application/json",
                            response_schema=response_schema,
                        ),
                    )
                    if not response or not response.text:
                        raise ValueError("Gemini 返回内容为空 (None)")
                    return response.text

                except Exception as e:
                    err_str = str(e)
                    if "402" in err_str or "prepayment credits are depleted" in err_str.lower():
                        raise RuntimeError(f"❌ [Key#{key_label}] 预付费余额已耗尽 (402)，停止重试！")

                    is_rate_limit = (
                        "429" in err_str
                        or "RESOURCE_EXHAUSTED" in err_str
                        or "exhausted" in err_str.lower()
                    )
                    is_overloaded = (
                        "503" in err_str
                        or "UNAVAILABLE" in err_str
                        or "high demand" in err_str
                    )

                    if is_rate_limit:
                        print(
                            f"⚠️ [Key#{key_label} | {current_model}] 触发 429 限流 "
                            f"(详情: {err_str[:120]})，退避 {backoff_delay:.1f}s..."
                        )
                        time.sleep(backoff_delay)
                        backoff_delay = min(backoff_delay * 2, 16.0)
                        continue

                    if is_overloaded:
                        print(
                            f"⚠️ [Key#{key_label} | {current_model}] 服务端 503 拥堵，"
                            f"等待 {backoff_delay:.1f}s 后重试..."
                        )
                        time.sleep(backoff_delay)
                        backoff_delay = min(backoff_delay * 2, 16.0)
                        continue

                    print(
                        f"⚠️ [Key#{key_label} | {current_model}] 异常 ({err_str[:80]})，切换重试..."
                    )
                    time.sleep(1.0)

            if model_idx < len(self.models_to_try) - 1:
                next_model = self.models_to_try[model_idx + 1]
                print(
                    f"🔄 [{current_model}] 所有 Key 均受限，无缝降级至备用模型: [{next_model}]..."
                )
                time.sleep(1.5)

        raise RuntimeError(
            "❌ 致命错误：3 个 API Key 及所有备用模型的调用额度均已耗尽！"
        )

    def generate(self, prompt: str, system_prompt: str = None) -> str:
        """通用文本生成接口"""
        _, client = self._get_next_client()
        config = (
            types.GenerateContentConfig(system_instruction=system_prompt)
            if system_prompt
            else None
        )
        response = client.models.generate_content(
            model=self.models_to_try[0], contents=prompt, config=config
        )
        return response.text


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
