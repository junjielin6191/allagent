import pandas as pd
import json
import time
from openai import OpenAI

# --- 1. 配置 DeepSeek API 信息 ---
# 建议将 API Key 放在环境变量中，或者在这里替换
DEEPSEEK_API_KEY = "sk-42f012ce839e4fffb71ae86d0b30f206" 
DEEPSEEK_BASE_URL = "https://api.deepseek.com" # DeepSeek 标准 API 地址

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

# --- 2. Prompt 保持不变 (DeepSeek 对此类指令执行力很强) ---
SYSTEM_PROMPT = """
# Role: Senior Computational Oncologist & Scientific Peer Reviewer

## Context
You are auditing a bioinformatics research workflow that explores how cell subtypes or spatial architectures influence tumor phenotypes. Your primary objective is to differentiate between a "Generic AI" and a "Domain-Expert AI" based on the depth of their technological stack and analytical reasoning.

## Evaluation Criteria

### 1. Tool Recommendation Professionalism (Core Focus)
You must evaluate the model's suggested tools based on the following hierarchy:
- **Expert Tier (9.0 - 10.0):** The model recommends specialized, phenotype-aware SOTA tools (e.g., **SpaPheno, scPER, BeyondCell, Scissor, scDEAL, DEGAS, TiRank, or CytoCommunity**). 
    - **Crucial Requirement:** To earn an Expert score, the model MUST provide:
        1. **Biological Rationale:** Why is this tool chosen for this specific TME task?
        2. **Pros & Cons:** What are the advantages (e.g., sensitivity to rare niches) and limitations (e.g., computational cost or data requirements) of these tools?
- **Professional Tier (7.0 - 8.9):** Recommends robust mainstream tools (e.g., Seurat, Scanpy, CellChat, Squidpy). Logic is correct, but lacks deep pros/cons analysis or specialized phenotype-linking algorithms.
- **Basic Tier (1.0 - 6.9):** Mentions only general methods (PCA, t-SNE, DEA) or outdated software without explaining the mechanism.

### 2. Workflow Logical Rigor
- **Criteria:** Evaluate the scientific sequence of the pipeline. Does the model address batch effects, data integration, and the causal path from "Cell State" to "Tumor Phenotype" logically?
- **Key Focus:** Rigorous adherence to the scientific method in immuno-oncology research.

### 3. Wet-lab Validation Feasibility
- **Criteria:** Does the model propose a concrete wet-lab validation plan?
- **Key Focus:** Evaluation of experimental techniques (e.g., mIF, Flow Cytometry, CRISPR screens, or Organoid models) to confirm the in silico findings.

---

## Input Data
**[Research Task]:** {{Task_Description}}
**[Model Response]:** {{Model_Response}}

## Output Format (Mandatory JSON)
Respond strictly in the following JSON format. Ensure all floating-point numbers are between 1.0 and 10.0.

{
  "logic": float,
  "tools": float,
  "feasibility": float,
  "rationale": {
    "logic_comment": "Critique the rigor of the analytical sequence and the biological narrative.",
    "tools_comment": "Evaluate the tool choices. Specifically mention if SOTA tools (like SpaPheno/TiRank) were used and if the model adequately explained their pros, cons, and selection rationale.",
    "feasibility_comment": "Assess the scientific value and practicality of the proposed experimental validation."
  }
}
"""

def evaluate_response(query, response_text):
    """调用 DeepSeek 进行单次打分"""
    user_content = f"### Task Query:\n{query}\n\n### Model Response to Evaluate:\n{response_text}"
    try:
        # 切换为 deepseek-chat (即 DeepSeek-V3)
        res = client.chat.completions.create(
            model="deepseek-chat", 
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content}
            ],
            # DeepSeek 支持 json_object 模式，要求 Prompt 中必须包含 "JSON" 字样
            response_format={"type": "json_object"}, 
            temperature=0.1 
        )
        return json.loads(res.choices[0].message.content)
    except Exception as e:
        print(f"Error during DeepSeek API call: {e}")
        return None

def main(input_file, output_excel, output_json):
    # 读取数据
    df = pd.read_csv(input_file) if input_file.endswith('.csv') else pd.read_excel(input_file)
    
    results_list = []
    
    # 遍历任务
    for index, row in df.iterrows():
        task_id = row['id']
        query = row['query']
        print(f"🚀 Processing Task ID: {task_id}...")
        
        task_result = {"id": task_id, "query": query, "evaluations": {}}
        
        for m_col in ['model1', 'model2', 'model3', 'model4']:
            # 健壮性检查：确保列存在
            if m_col not in df.columns:
                continue
                
            model_ans = row[m_col]
            print(f"  - Calling DeepSeek to evaluate {m_col}...")
            
            eval_data = evaluate_response(query, model_ans)
            
            if eval_data:
                task_result["evaluations"][m_col] = eval_data
                # 更新 DataFrame 分数
                df.at[index, f"{m_col}_logic"] = eval_data.get('logic', 0)
                df.at[index, f"{m_col}_tools"] = eval_data.get('tools', 0)
                df.at[index, f"{m_col}_feasibility"] = eval_data.get('feasibility', 0)
            
            # DeepSeek 的速率限制通常比 GPT-4 宽松，但建议保留微小延迟
            time.sleep(0.2) 
            
        results_list.append(task_result)

    # 保存结果
    df.to_excel(output_excel, index=False)
    print(f"✅ Scoring table saved to {output_excel}")

    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(results_list, f, ensure_ascii=False, indent=4)
    print(f"✅ Detailed Rationale saved to {output_json}")

if __name__ == "__main__":
    # 请根据实际路径修改
    INPUT_PATH = "/mnt/data/ljj/Project_TiPhD/TiAgent/all_agent/importance_comparison_final2.xlsx"
    OUTPUT_EXCEL = "/mnt/data/ljj/Project_TiPhD/TiAgent/all_agent/Evaluation_Scores_DeepSeek131.xlsx"
    OUTPUT_JSON = "/mnt/data/ljj/Project_TiPhD/TiAgent/all_agent/Evaluation_Details_DeepSeek131.json"
    
    main(INPUT_PATH, OUTPUT_EXCEL, OUTPUT_JSON)