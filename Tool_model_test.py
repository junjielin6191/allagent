import requests
import json
import pandas as pd
import os

# --- 配置区域 ---
url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
api_key = "AIzaSyAMuKnMNXkeoGadLierPaQ6qvA93NfqTnY"  # 请替换为您新生成的 API Key
input_path = "/mnt/data/ljj/Project_TiPhD/TiAgent/all_agent/test_query.xlsx"
output_excel_path = "/mnt/data/ljj/Project_TiPhD/TiAgent/all_agent/test_results.xlsx"
output_json_path = "/mnt/data/ljj/Project_TiPhD/TiAgent/all_agent/test_results.json"

headers = {
    'Content-Type': 'application/json',
    'x-goog-api-key': api_key
}
import requests
import json
# Qwen: Qwen3 Next 80B A3B Instruct (free)

response = requests.post(
  url="https://openrouter.ai/api/v1/chat/completions",
  headers={
    "Authorization": "Bearer <OPENROUTER_API_KEY>",
    "Content-Type": "application/json",
    "HTTP-Referer": "<YOUR_SITE_URL>", # Optional. Site URL for rankings on openrouter.ai.
    "X-Title": "<YOUR_SITE_NAME>", # Optional. Site title for rankings on openrouter.ai.
  },
  data=json.dumps({
    "model": "qwen/qwen3-next-80b-a3b-instruct:free",
    "messages": [
      {
        "role": "user",
        "content": "What is the meaning of life?"
      }
    ]
  })
)
# --- 1. 读取数据 ---
df = pd.read_excel(input_path, sheet_name='analysis')
results = []

print(f"开始测试，共有 {len(df)} 条数据...")

# --- 2. 循环请求 ---
for index, row in df.iterrows():
    query_id = row['id']
    query_text = row['query']
    
    data = {
        "contents": [{"parts": [{"text": query_text}]}]
    }
    
    try:
        response = requests.post(url, headers=headers, json=data)
        response_json = response.json()
        
        # 解析模型返回的文本内容
        answer = response_json['candidates'][0]['content']['parts'][0]['text']
        print(f"[{index+1}/{len(df)}] ID: {query_id} 请求成功")
        
    except Exception as e:
        answer = f"Error: {str(e)}"
        print(f"[{index+1}/{len(df)}] ID: {query_id} 请求失败: {e}")

    # 保存单条结果
    result_entry = {
        "id": query_id,
        "query": query_text,
        "result": answer
    }
    results.append(result_entry)

# --- 3. 保存结果 ---

# 保存为 Excel
df_result = pd.DataFrame(results)
df_result.to_excel(output_excel_path, index=False)

# 保存为 JSON
with open(output_json_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=4)

print(f"\n测试完成！\nExcel 结果已保存至: {output_excel_path}\nJSON 结果已保存至: {output_json_path}")