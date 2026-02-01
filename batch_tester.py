import json
import os
import time
import re
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from openai import OpenAI

# --- 导入 Paper_Agent 核心模块 ---
from Paper_Agent.main import (
    load_rag_assets, 
    run_rag_pipeline, 
    API_KEY, 
    API_BASE
)

# --- 导入 Tool_Agent 核心模块 ---
from Tool_Agent.env_desc import library_content_dict
from Tool_Agent.know_how.loader import KnowHowLoader
from Tool_Agent.model.retriever import ToolRetriever
from Tool_Agent.agent.planner_agent import PlannerAgent
from Tool_Agent.llm import get_llm

class TiAgentTester:
    def __init__(self):
        # 初始化 OpenAI 客户端
        self.client = OpenAI(api_key=API_KEY, base_url=API_BASE)
        
        # 1. 初始化 Paper_Agent 资产 (FAISS 索引与数据)
        print("📦 正在加载 Paper_Agent 资产...")
        self.index, self.id_map, self.rag_data = load_rag_assets()
        
        # 2. 初始化 Tool_Agent 资源
        print("🛠️ 正在预加载 Tool_Agent 资源...")
        self.base_path = Path("/mnt/data/ljj/Project_TiPhD/TiAgent/all_agent")
        know_how_dir = str(self.base_path / "Tool_Agent" / "know_how")
        self.loader = KnowHowLoader(know_how_dir=know_how_dir)
        self.know_how_docs = self.loader.get_all_documents()
        
        # 核心：整合实验记录和优化工具识别
        self.all_tool_resources = self._prepare_tool_resources()
        
        # 实例化 Tool_Agent 组件
        self.retriever = ToolRetriever()
        self.retriever_llm = get_llm(model="gpt-4o", temperature=0.0, api_key=API_KEY)
        self.planner = PlannerAgent(llm="gpt-4o", temperature=0.0, api_key=API_KEY)

    def _prepare_tool_resources(self) -> Dict[str, List[Any]]:
        """构建优化后的资源池，支持无标签工具和实验记录"""
        tools, libraries = [], []
        tags = ["[CLI Tool]", "[Python Package]", "[R Package]"]
        tool_keywords = ["software", "package", "tool", "method", "algorithm", "pipeline", "toolkit"]
        
        for name, desc in library_content_dict.items():
            if name.endswith(('.parquet', '.tsv', '.csv', '.pkl')): continue
            formatted_entry = f"【{name}】: {desc}"
            # 兼容识别逻辑：通过标签或关键词补偿
            if any(tag in desc for tag in tags) or any(kw in desc.lower() for kw in tool_keywords):
                tools.append(formatted_entry)
            else:
                libraries.append(formatted_entry)

        # 整合结构化实验协议
        combined_know_how = [{"id": doc['id'], "description": doc['description'], "content": doc['content']} for doc in self.know_how_docs]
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

    def extract_pmids(self, text: str) -> str:
        """从答案文本中提取所有 PMID 编号"""
        pmids = re.findall(r'PMID:\s*(\d+)', text)
        return ",".join(sorted(list(set(pmids)))) if pmids else "N/A"

    def test_paper_agent(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Paper_Agent 批量测试，捕获带有 PMID 引用的答案"""
        results = []
        for _, row in df.iterrows():
            q_id, query = row['id'], row['query']
            print(f"📄 Testing Paper_Agent [{q_id}]: {query}")
            try:
                start_time = time.time()
                # 调用 RAG 流程，答案中已包含 PMID 引用
                answer, _ = run_rag_pipeline(self.client, query, self.index, self.id_map, self.rag_data, [])
                results.append({
                    "id": q_id,
                    "query": query,
                    "answer": answer,
                    "pmids": self.extract_pmids(answer), # 提取 PMID 列表供 Excel 使用
                    "latency": round(time.time() - start_time, 2),
                    "status": "success"
                })
            except Exception as e:
                results.append({"id": q_id, "query": query, "answer": f"Error: {e}", "pmids": "N/A", "status": "failed"})
        return results

    def test_tool_agent(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Tool_Agent 批量测试，生成实验与分析规划"""
        results = []
        for _, row in df.iterrows():
            q_id, query = row['id'], row['query']
            print(f"🔧 Testing Tool_Agent [{q_id}]: {query}")
            try:
                start_time = time.time()
                retrieved = self.retriever.prompt_based_retrieval(query, self.all_tool_resources, self.retriever_llm)
                plan = self.planner.go(query, retrieved)
                results.append({
                    "id": q_id,
                    "query": query,
                    "answer": plan,
                    "latency": round(time.time() - start_time, 2),
                    "status": "success"
                })
            except Exception as e:
                results.append({"id": q_id, "query": query, "answer": f"Error: {e}", "status": "failed"})
        return results

if __name__ == "__main__":
    tester = TiAgentTester()
    
    # 路径配置
    input_file = "/mnt/data/ljj/Project_TiPhD/TiAgent/all_agent/test_query.xlsx"
    output_excel = "/mnt/data/ljj/Project_TiPhD/TiAgent/all_agent/test_results_final.xlsx"
    
    print(f"📂 正在处理测试文件: {input_file}")
    xls = pd.ExcelFile(input_file)
    final_sheets = {}
    json_results = {"paper_agent": [], "tool_agent": []}

    # 1. 处理 Paper_Agent Sheets (celltype, spatialayer)
    for sheet in ['celltype', 'spatialayer']:
        if sheet in xls.sheet_names:
            df = pd.read_excel(input_file, sheet_name=sheet)
            res = tester.test_paper_agent(df)
            json_results["paper_agent"].extend(res)
            # 合并结果：增加 answer 和 pmids 列
            res_df = pd.DataFrame(res)
            final_sheets[sheet] = pd.merge(df, res_df[['id', 'answer', 'pmids']], on='id', how='left')

    # 2. 处理 Tool_Agent Sheet (analysis)
    if 'analysis' in xls.sheet_names:
        df = pd.read_excel(input_file, sheet_name='analysis')
        res = tester.test_tool_agent(df)
        json_results["tool_agent"].extend(res)
        res_df = pd.DataFrame(res)
        final_sheets['analysis'] = pd.merge(df, res_df[['id', 'answer']], on='id', how='left')

    # 保存 JSON 结果
    with open("batch_test_results.json", "w", encoding="utf-8") as f:
        json.dump(json_results, f, ensure_ascii=False, indent=2)

    # 保存 Excel 结果
    with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:
        for sheet_name, df_final in final_sheets.items():
            df_final.to_excel(writer, sheet_name=sheet_name, index=False)
    
    print(f"\n✅ 批量测试完成！结果已保存至: {output_excel}")