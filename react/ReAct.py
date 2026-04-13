import re
from llm import HelloAgentsLLM
from tools import ToolExecutor, search

REACT_PROMPT_TEMPLATE = """
请注意，你是一个有能力调用外部工具的智能助手。
可用工具如下：
{tools}

你每次回复只能做“一步”，必须严格遵守以下规则：
1. 只能输出一个 Thought
2. 只能输出一个 Action
3. 不要输出 Observation
4. 不要输出多个 Action
5. 不要输出 <think>、</think>、[TOOL_CALL]、JSON、代码块
6. 当信息不足时，Action 必须是 tool_name[tool_input]
7. 当信息足够时，Action 必须是 Finish[最终答案]
8. 如果问题包含“最新”“当前”“最近”“2024”“2025”“发布”“价格”“新闻”等实时性信息，第一步禁止直接输出 Finish，必须先调用 Search 工具
9. 如果 History 里还没有任何 Observation，且问题属于实时性问题，则必须先 Search，再根据 Observation 总结答案

输出格式必须严格为：

Thought: ...
Action: ...

现在，请开始解决以下问题：
Question: {question}
History: {history}
"""
class ReActAgent:
    def __init__(self, llm_client: HelloAgentsLLM, tool_executor: ToolExecutor, max_steps: int = 5):
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        self.history = []

    def run(self, question: str):
        self.history = []
        current_step = 0
        while current_step < self.max_steps:
            current_step += 1
            print(f"第{current_step}步")

            tool_desc = self.tool_executor.getAvailableTools()
            history_str = "\n".join(self.history)
            prompt = REACT_PROMPT_TEMPLATE.format(tools=tool_desc, question=question, history=history_str)

            messages = [{"role": "user", "content": prompt}]
            response_text = self.llm_client.think(messages=messages)
            if not response_text:
                print("错误：LLM未能返回有效响应。")
                break
            thought, action = self._parse_output(response_text)
            if thought:
                print(f"🤔 思考: {thought}")
            if not action:
                print("警告：未能解析出有效的Action，将要求模型按格式重试。")
                self.history.append("Observation: 你的回复缺少合法的 Action。请严格输出 `Thought:` 和 `Action:`，且 Action 必须是 `工具名[参数]` 或 `Finish[最终答案]`。")
                continue
            if action.startswith("Finish"):
                final_answer = self._parse_action_input(action)
                if not final_answer:
                    print("警告：Finish 中未提取到有效答案，将要求模型重新按格式输出。")
                    self.history.append("Observation: 你使用了 Finish，但没有提供 `Finish[最终答案]` 形式的完整内容。请重新输出。")
                    continue
                print(f"🎉 最终答案: {final_answer}")
                return final_answer
            tool_name, tool_input = self._parse_action(action)
            if not tool_name or not tool_input:
                print("警告：Action 格式无效，将要求模型修正后重试。")
                self.history.append("Observation: 无效的 Action 格式。请使用 `工具名[参数]` 或 `Finish[最终答案]`。")
                continue
            print(f"🎬 行动: {tool_name}[{tool_input}]")
            tool_function = self.tool_executor.getTool(tool_name)
            observation = tool_function(tool_input) if tool_function else f"错误：未找到名为 '{tool_name}' 的工具。"
            print(f"👀 观察: {observation}")
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")
        print("已达到最大步数，流程终止。")
        return None

    def _parse_output(self, text: str):
        normalized_text = self._normalize_response(text)
        thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", normalized_text, re.DOTALL)
        action_match = re.search(r"Action:\s*([^\n]+)", normalized_text)
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action

    def _parse_action(self, action_text: str):
        match = re.match(r"(\w+)\[(.*?)\]", action_text, re.DOTALL)
        return (match.group(1), match.group(2).strip()) if match else (None, None)

    def _parse_action_input(self, action_text: str):
        bracket_match = re.match(r"\w+\[(.*)\]", action_text, re.DOTALL)
        if bracket_match:
            return bracket_match.group(1).strip()

        unclosed_finish_match = re.match(r"Finish\[(.*)", action_text, re.DOTALL)
        if unclosed_finish_match:
            return unclosed_finish_match.group(1).strip()

        fallback_match = re.match(r"Finish\s*[:：]?\s*(.*)", action_text, re.DOTALL)
        if fallback_match:
            return fallback_match.group(1).strip()

        return ""

    @staticmethod
    def _normalize_response(text: str) -> str:
        """
        清洗模型偶发返回的额外标记，提升 Thought/Action 解析成功率。
        """
        normalized = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        normalized = re.sub(r"```[\w-]*", "", normalized)
        return normalized.replace("```", "").strip()


if __name__ == '__main__':
    llm = HelloAgentsLLM()
    tool_executor = ToolExecutor()
    search_desc = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
    tool_executor.registerTool("Search", search_desc, search)
    agent = ReActAgent(llm_client=llm, tool_executor=tool_executor)
    question = "华为最新的手机是哪一款？它的主要卖点是什么？"
    agent.run(question)
