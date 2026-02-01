


# --- 导入 Tool_Agent 核心模块 ---
API_KEY = "sk-GBBQQWHSKHU76HFS5tsHmmffzbQi1dnLy5VdnPU6Kp9gtm3n"
API_BASE = "https://api.bianxie.ai/v1" 


# --- 环境变量配置 (请确保已在终端 export 以下变量) ---
# export GEMINI_API_KEY='AIzaSyAMuKnMNXkeoGadLierPaQ6qvA93NfqTnY'
# export DEEPSEEK_API_KEY='sk-42f012ce839e4fffb71ae86d0b30f206'
# export OPENAI_API_KEY='sk-GBBQQWHSKHU76HFS5tsHmmffzbQi1dnLy5VdnPU6Kp9gtm3n'
import json
import os
import time
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from openai import OpenAI
from google import genai

# --- 导入 Tool_Agent 核心模块 ---
from Tool_Agent.env_desc import library_content_dict
from Tool_Agent.know_how.loader import KnowHowLoader
from Tool_Agent.model.retriever import ToolRetriever
from Tool_Agent.agent.planner_agent import PlannerAgent
from Tool_Agent.llm import get_llm

# --- 核心配置：使用你提供的中转 API ---
BIANXIE_API_KEY = "sk-GBBQQWHSKHU76HFS5tsHmmffzbQi1dnLy5VdnPU6Kp9gtm3n"
BIANXIE_BASE_URL = "https://api.bianxie.ai/v1"

# --- 环境变量安全加载 (Gemini/DeepSeek 保持原样) ---
def get_env_key(key_name):
    return os.environ.get(key_name)

GEMINI_KEY = get_env_key("GEMINI_API_KEY")
DEEPSEEK_KEY = get_env_key("DEEPSEEK_API_KEY")

class TiAgentImportanceComparisonTester:
    def __init__(self):
        # 1. 仅为 TiAgent 加载数据库资源
        print("🛠️ 正在为 TiAgent 加载 TiPhD 数据库资源...")
        self.base_path = Path("/mnt/data/ljj/Project_TiPhD/TiAgent/all_agent")
        know_how_dir = str(self.base_path / "Tool_Agent" / "know_how")
        self.loader = KnowHowLoader(know_how_dir=know_how_dir)
        self.know_how_docs = self.loader.get_all_documents()
        
        self.all_tool_resources = self._prepare_tool_resources()
        
        # --- 修改点 1: 确保 TiAgent 内部组件使用正确的 API 和 Base URL ---
        # 注意：这里假设 get_llm 能够透传 api_base，如果 get_llm 不支持，可能需要手动配置环境变量
        os.environ["OPENAI_API_BASE"] = BIANXIE_BASE_URL 
        
        self.ti_retriever = ToolRetriever()
        self.ti_retriever_llm = get_llm(model="gpt-4o", temperature=0.0, api_key=BIANXIE_API_KEY)
        self.ti_planner = PlannerAgent(llm="gpt-4o", temperature=0.0, api_key=BIANXIE_API_KEY)

        # 2. 初始化 Baseline 客户端
        print("🌐 正在初始化通用模型客户端 (用于 Baseline 测试)...")
        self.gemini_client = genai.Client(api_key=GEMINI_KEY) if GEMINI_KEY else None
        self.deepseek_client = OpenAI(api_key=DEEPSEEK_KEY, base_url="https://api.deepseek.com") if DEEPSEEK_KEY else None
        
        # --- 修改点 2: 显式指定 OpenAI 客户端的 base_url ---
        self.openai_client = OpenAI(api_key=BIANXIE_API_KEY, base_url=BIANXIE_BASE_URL)

    def _prepare_tool_resources(self) -> Dict[str, List[Any]]:
        """整合实验记录和生信工具 (逻辑保持不变)"""
        tools, libraries = [], []
        tags = ["[CLI Tool]", "[Python Package]", "[R Package]"]
        tool_keywords = ["software", "package", "tool", "method", "algorithm", "pipeline", "toolkit"]
        
        for name, desc in library_content_dict.items():
            if name.endswith(('.parquet', '.tsv', '.csv', '.pkl')): continue
            formatted_entry = f"【{name}】: {desc}"
            if any(tag in desc for tag in tags) or any(kw in desc.lower() for kw in tool_keywords):
                tools.append(formatted_entry)
            else:
                libraries.append(formatted_entry)

        combined_know_how = [{"id": d['id'], "description": d['description'], "content": d['content']} for d in self.know_how_docs]
        exp_path = self.base_path / "Paper_Agent" / "database" / "data" / "json" / "experiment_records.json"
        if exp_path.exists():
            with open(exp_path, 'r', encoding='utf-8') as f:
                for rec in json.load(f):
                    combined_know_how.append({
                        "id": f"Protocol: {rec.get('Experimental_Design')}",
                        "description": f"Target: {rec.get('Purpose')}",
                        "content": f"Methodology: {rec.get('Methodology')}\nAnalyses: {rec.get('Key_Analyses')}"
                    })
        return {"tools": tools, "libraries": libraries, "know_how": combined_know_how}

    def run_ti_agent_path(self, query: str) -> str:
        """运行完整的 TiAgent 流程"""
        try:
            retrieved = self.ti_retriever.prompt_based_retrieval(query, self.all_tool_resources, self.ti_retriever_llm)
            plan = self.ti_planner.go(query, retrieved)
            return plan
        except Exception as e:
            return f"TiAgent Error: {e}"

    def run_baseline_path(self, model_name: str, query: str) -> str:
        """基准模型调用"""
        system_prompt = "You are a professional bioinformatics expert. Provide a detailed workflow or experimental design based on your internal knowledge."
        try:
            if "gemini" in model_name and self.gemini_client:
                response = self.gemini_client.models.generate_content(
                    model=model_name, config={"system_instruction": system_prompt}, contents=query
                )
                return response.text
            
            # 区分 DeepSeek 和 OpenAI (GPT)
            client = self.deepseek_client if "deepseek" in model_name else self.openai_client
            if not client: return "Key missing"
            
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": query}],
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Baseline Error ({model_name}): {e}"

    def execute_comparison(self, df: pd.DataFrame, baselines: List[str]):
        """执行对比测试 (逻辑保持不变)"""
        results = []
        for _, row in df.iterrows():
            q_id, query = row['id'], row['query']
            print(f"\n🚀 测试 ID {q_id}: {query}")
            res_entry = {"id": q_id, "query": query}
            
            print("   -> TiAgent (With DB)...")
            start = time.time()
            res_entry["answer_TiAgent"] = self.run_ti_agent_path(query)
            res_entry["latency_TiAgent"] = round(time.time() - start, 2)
            
            for model in baselines:
                print(f"   -> Baseline ({model})...")
                start = time.time()
                res_entry[f"answer_{model}"] = self.run_baseline_path(model, query)
                res_entry[f"latency_{model}"] = round(time.time() - start, 2)
            results.append(res_entry)
            
        return results

if __name__ == "__main__":
    tester = TiAgentImportanceComparisonTester()
    input_file = "/mnt/data/ljj/Project_TiPhD/TiAgent/all_agent/test_query.xlsx"
    output_excel = "/mnt/data/ljj/Project_TiPhD/TiAgent/all_agent/importance_comparison_final.xlsx"
    
    # 按照你的需求设置顺序
    baselines_order = ["gpt-4", "gpt-4o", "deepseek-chat"]
    
    df_analysis = pd.read_excel(input_file, sheet_name='analysis')
    final_data = tester.execute_comparison(df_analysis, baselines_order)
    
    res_df = pd.DataFrame(final_data)
    cols = ["id", "answer_TiAgent"] + [f"answer_{m}" for m in baselines_order]
    final_merged = pd.merge(df_analysis, res_df[cols], on='id', how='left')
    final_merged.to_excel(output_excel, index=False)
    
    with open("importance_comparison.json", "w", encoding="utf-8") as f:
        json.dump(final_data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 任务完成！结果已保存。")