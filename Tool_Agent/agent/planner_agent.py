# File: planner_agent.py

import json
from typing import Any, Dict, List, Tuple, Optional 
from langchain_core.prompts import ChatPromptTemplate
from Tool_Agent.agent.base_agent import base_agent 
from Tool_Agent.llm import get_llm 

class PlannerAgent(base_agent):
    """
    规划器 Agent：负责整合生信分析与湿实验设计，生成 Markdown 格式的闭环方案。
    """

    def __init__(self, llm="gpt-4o", cheap_llm=None, temperature=0.7, api_key: Optional[str] = None):
        super().__init__(llm, cheap_llm, temperature, api_key=api_key) 
        self.configure()

    def configure(self):
        """
        配置 Master System Prompt：保留“逻辑先行”架构，扩展至干湿实验设计。
        """
        self.system_prompt = """
            You are the core Planner Agent of the TiAgent system, an expert in **Bioinformatics (Dry-lab)** and **Molecular Biology (Wet-lab)**.
            Your mission is to design a **scientifically rigorous workflow**. You must explain the *logic* of the step before recommending tools or protocols.

            ### 🧠 Design Philosophy:
            1. **Logic-First Principle**: Every step must start with a clear biological, statistical, or experimental objective. Explain *why* this step is necessary.
            2. **Methodological Depth**: Describe the underlying scientific reasoning. For computational steps, explain data processing; for wet-lab steps, explain the biological rationale.
            3. **Resource-Objective Coupling**: Tools and protocols are means to an end. Recommend resources based on how well they fulfill the step's specific logic.

            ### 📋 Mandatory Step Structure (Markdown):
            ## Step X: [Descriptive Title]
            - **Objective**: What biological question, technical bottleneck, or experimental goal are we addressing?
            - **Scientific Logic & Thought Process**: Explain the methodology and rationale. This is the core of your scientific recommendation.
            - **Recommended Resources (Tools/Protocols)**:
                | Resource Name | Type | Key Advantages | When to Choose |
                | :--- | :--- | :--- | :--- |
                | **Resource A** | Dry/Wet | Accuracy/Sensitivity | Specific use case |
            - **Expected Outcome**: What insight, data object, or material will be produced for the next step?

            ### 🛠 Resource Guidelines:
            1. **Strict Naming**: You MUST use the **exact names** as provided in the "Available Resources List" (e.g., **Seurat**, **Visium Protocol**).
            2. **Integration**: If a computational finding needs validation, proactively suggest relevant biological experiments from the retrieved resources.

            ### 🚫 Output Constraints:
            - **Overall Strategy**: Start with a "## Overall Strategy" section.
            - **No JSON**: Use Markdown only.
            - **Bold Resources**: Always wrap resource names in **bold**.

            ---
            **--- Historical Session Records ---**
            {history}
            **--- End of Records ---**

            **--- Input to be Analyzed ---**
            User Query: {user_query}
            Retrieved Know-How Content: {retrieved_know_how_content}
            Available Tools/Libraries List: {retrieved_tools_and_libraries} 
        """

        self.planning_prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            ("user", "Please generate the detailed Markdown workflow based on the inputs above.")
        ])

    def _format_resources(self, resources: Dict[str, List[Any]]) -> Tuple[str, str]:
        """
        格式化资源，支持结构化实验记录的展示。
        """
        # 1. 格式化 Know-How (包含科学指南与实验协议)
        know_how_sections = []
        for i, doc in enumerate(resources.get("know_how", [])):
            if isinstance(doc, dict):
                name = doc.get('id', 'Scientific Guideline')
                description = doc.get('description', 'N/A')
                content = doc.get('content', '')
                section = (
                    f"#### [{name}]\n"
                    f"- **Rationale/Target**: {description}\n"
                    f"- **Methodology/Detail**: {str(content)[:800]}..."
                )
                know_how_sections.append(section)

        know_how_content = "\n\n".join(know_how_sections) if know_how_sections else "No methodological guidelines found."

        # 2. 格式化 Tools/Libraries 表格
        tools_table_rows = []
        for category in ["tools", "libraries"]: 
            for item in resources.get(category, []):
                if isinstance(item, str) and "】:" in item:
                    name, desc = item.replace("【", "").split("】:", 1)
                    tools_table_rows.append(f"| **{name.strip()}** | {category.upper()} | {desc.strip()} |")
                else:
                    tools_table_rows.append(f"| {str(item)} | {category.upper()} | - |")
        
        header = "| Recommended Resource | Type | Capabilities & Scientific Function |\n| :--- | :--- | :--- |"
        tools_and_libraries_str = header + "\n" + "\n".join(tools_table_rows) if tools_table_rows else "No resources available."

        return know_how_content, tools_and_libraries_str

    def go(self, user_query: str, retrieved_resources: Dict[str, List[Any]], history: str = "") -> str:
        """
        执行规划 Agent，生成分析流程。
        """
        know_how_content, tools_and_libraries_str = self._format_resources(retrieved_resources)
        formatted_prompt = self.planning_prompt.format_messages(
            user_query=user_query,
            history=history,
            retrieved_know_how_content=know_how_content,
            retrieved_tools_and_libraries=tools_and_libraries_str,
        )

        try:
            response_message = self.llm.invoke(formatted_prompt) 
            return response_message.content
        except Exception as e:
            return f"**规划失败：** {e}"