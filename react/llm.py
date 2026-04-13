import os
import re
from openai import OpenAI
from dotenv import load_dotenv
from typing import Dict, List, Optional

# 加载环境变量
load_dotenv()


class HelloAgentsLLM:
    def __init__(self, model: str = None, apiKey: str = None, baseUrl: str = None, timeout: int = None):
        """"
        初始化客户端。优先使用传入参数，没有就用环境变量
        """
        self.model = model or os.getenv("LLM_MODEL_ID")
        apiKey = apiKey or os.getenv("LLM_API_KEY")
        baseUrl = baseUrl or os.getenv("LLM_BASE_URL")
        timeout = timeout or int(os.getenv("LLM_TIMEOUT", 60))
        if not all([self.model, apiKey, baseUrl]):
            raise ValueError("模型ID、API密钥和服务地址必须被提供或在.env文件中定义。")
        self.client = OpenAI(api_key=apiKey, base_url=baseUrl, timeout=timeout)

    def think(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0,
        show_stream: bool = False,
    ) -> Optional[str]:
        """
        调用大语言模型进行思考，并返回其响应。
        """
        print(f"调用{self.model}模型")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True,
            )
            print("大模型响应成功：")
            collected_content = []
            for chunk in response:
                content = chunk.choices[0].delta.content or ""
                if show_stream and content:
                    print(self._strip_think_tags(content), end="", flush=True)
                collected_content.append(content)
            if show_stream:
                print()
            full_text = "".join(collected_content)
            return self._strip_think_tags(full_text).strip()
        except Exception as e:
            print(f"发生错误{e}")
            return None

    @staticmethod
    def _strip_think_tags(text: str) -> str:
        """
        过滤部分推理模型返回的 <think>...</think> 内容，避免原样显示。
        """
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)


if __name__ == '__main__':
    try:
        llmClient = HelloAgentsLLM()
        exampleMessages = [
            {"role": "system", "content": "You are a helpful assistant that writes Python code."},
            {"role": "user", "content": "写一个快速排序的算法代码"},
        ]
        print("调用llm")
        reponseText = llmClient.think(exampleMessages, show_stream=True)
        if reponseText:
            print("\n\n模型完整响应")
    except ValueError as e:
        print(e)
