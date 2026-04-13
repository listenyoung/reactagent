from dotenv import load_dotenv
load_dotenv()
import os
from serpapi import SerpApiClient
from typing import Any, Callable, Dict

def search(query: str) -> str:
    """
    一个基于 SerpApi 的网页搜索工具。
    优先返回 answer_box、knowledge_graph，否则返回自然搜索结果摘要。
    """
    print(f"正在执行[SerpApi]网页搜索: {query}")
    try:
        api_key = os.getenv("SERPAPI_API_KEY")
        if not api_key:
            return "错误：SERPAPI_API_KEY 未在环境变量中配置。"

        params = {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "gl": "cn",
            "hl": "zh-cn",
        }

        search_client = SerpApiClient(params)
        results = search_client.get_dict()

        # 1. answer_box
        if "answer_box_list" in results and results["answer_box_list"]:
            answers = [str(item) for item in results["answer_box_list"][:3]]
            return "\n".join(answers)

        if "answer_box" in results:
            answer_box = results["answer_box"]
            answer = (
                answer_box.get("answer")
                or answer_box.get("snippet")
                or answer_box.get("title")
            )
            if answer:
                return str(answer)

        # 2. knowledge_graph
        if "knowledge_graph" in results:
            kg = results["knowledge_graph"]
            desc = kg.get("description") or kg.get("title")
            if desc:
                return str(desc)

        # 3. organic_results
        if "organic_results" in results and results["organic_results"]:
            snippets = []
            for i, res in enumerate(results["organic_results"][:3]):
                title = res.get("title", "无标题")
                snippet = res.get("snippet", "无摘要")
                snippets.append(f"[{i+1}] {title}\n{snippet}")
            return "\n\n".join(snippets)

        return f"对不起，没有找到关于“{query}”的信息。"

    except Exception as e:
        return f"搜索时发生错误: {e}"

class ToolExecutor:
    """
    一个工具执行器，负责管理和执行工具。
    """
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}

    def registerTool(self, name: str, description: str, func: Callable[[str], str]):
        """
        向工具箱中注册一个新工具。
        """
        if name in self.tools:
            print(f"警告：工具 '{name}' 已存在，将被覆盖。")
        self.tools[name] = {"description": description, "func": func}
        print(f"工具 '{name}' 已注册。")

    def getTool(self, name: str) -> Callable[[str], str]:
        """
        根据名称获取一个工具的执行函数。
        """
        return self.tools.get(name, {}).get("func")

    def getAvailableTools(self) -> str:
        """
        获取所有可用工具的格式化描述字符串。
        """
        return "\n".join([
            f"{name}:{info['description']}"
            for name,info in self.tools.items()
        ])
if __name__ == '__main__':
    toolExecutor = ToolExecutor()

    search_description = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
    toolExecutor.registerTool("Search",search_description,search)
    print("\n--- 可用的工具 ---")
    print(toolExecutor.getAvailableTools())
    print("\n--- 执行 Action: Search['英伟达最新的GPU型号是什么'] ---")
    tool_name = "Search"
    tool_input = "英伟达最新的GPU型号是什么"
    tool_function = toolExecutor.getTool(tool_name)
    if tool_function:
        observation = tool_function(tool_input)
        print("--- 观察 (Observation) ---")
        print(observation)
    else:
        print(f"错误：未找到名为 '{tool_name}' 的工具。")
