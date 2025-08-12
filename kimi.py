import os
import requests
import json
import pickle
from typing import List, Dict, Any, Optional
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
from langchain_core.runnables import Runnable, RunnableLambda

# 统一加载环境变量（避免重复调用）
load_dotenv()

# -------------------- 嵌入模型 --------------------
class KimiEmbeddings:
    def __init__(self, model: str = "text-embedding-v4"):
        """初始化Kimi嵌入模型
        
        Args:
            model: 嵌入模型名称，默认使用text-embedding-v4
        """
        self.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        self.api_key = os.getenv("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError("环境变量 DASHSCOPE_API_KEY 未设置，请检查配置")
        
        self.model = model
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

    def __call__(self, text: str) -> List[float]:
        return self.embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量生成文本嵌入
        
        Args:
            texts: 待嵌入的文本列表
        
        Returns:
            嵌入向量列表
        """
        if not texts:
            return []
            
        batch_size = 10
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            # 过滤空文本（避免无效API调用）
            batch = [text.strip() for text in batch if text.strip()]
            if not batch:
                continue
                
            payload = {"model": self.model, "input": batch}
            try:
                resp = requests.post(
                    f"{self.base_url}/embeddings",
                    headers=self.headers,
                    data=json.dumps(payload),
                    timeout=30
                )
                resp.raise_for_status()  # 触发HTTP错误（如401、403）
                resp_data = resp.json()
                
                # 检查API响应结构
                if "data" not in resp_data:
                    raise ValueError(f"嵌入API响应格式错误，缺少data字段: {resp_data}")
                
                all_embeddings.extend([item["embedding"] for item in resp_data["data"]])
            except requests.exceptions.Timeout:
                raise Exception(f"嵌入API调用超时（批次 {i//batch_size + 1}）")
            except requests.exceptions.HTTPError as e:
                raise Exception(f"嵌入API HTTP错误（批次 {i//batch_size + 1}）: {str(e)}")
            except Exception as e:
                raise Exception(f"嵌入API调用失败（批次 {i//batch_size + 1}）: {str(e)}")
        
        return all_embeddings

    def embed_query(self, text: str) -> List[float]:
        """生成单条文本的嵌入向量"""
        return self.embed_documents([text])[0]


# -------------------- 聊天模型 --------------------
from crawl import fetch_strikingly_docs  # 移到顶部导入，避免函数内重复导入

class ChatKimi(Runnable):
    def __init__(self, model: str = "kimi-k2-0711-preview"):
        """初始化Kimi聊天模型
        
        Args:
            model: 聊天模型名称，默认使用kimi-k2-0711-preview
        """
        self.base_url = "https://api.moonshot.cn/v1"
        self.api_key = os.getenv("MOONSHOT_API_KEY")
        if not self.api_key:
            raise ValueError("环境变量 MOONSHOT_API_KEY 未设置，请检查配置")
        
        self.model = model
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

    def get_url_content(self, url: str) -> str:
        """获取URL内容"""
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            return response.text
        except requests.exceptions.Timeout:
            raise Exception(f"获取URL内容超时: {url}")
        except requests.exceptions.HTTPError as e:
            raise Exception(f"获取URL内容HTTP错误: {str(e)}")
        except Exception as e:
            raise Exception(f"获取URL内容失败: {str(e)}")

    def answer_based_on_url(self, question: str, url: str) -> str:
        """基于指定URL的文档内容回答问题"""
        try:
            docs = fetch_strikingly_docs()  # 获取文档数据
        except Exception as e:
            return f"获取文档失败: {str(e)}"
        
        # 查找匹配URL的文档
        matched_doc = next((doc for doc in docs if doc.get("source") == url), None)
        
        if not matched_doc or not matched_doc.get("body"):
            return f"未找到URL对应的文档内容: {url}"
        
        # 构造消息
        messages = [
            {"role": "system", "content": "请严格根据提供的文档内容回答问题，不要编造信息"},
            {"role": "user", "content": f"问题: {question}\n\n文档内容: {matched_doc['body']}"}
        ]
        
        # 调用API获取回答
        try:
            answer = self.__call__(messages)
            return f"{answer}\n\n来源: {url}"
        except Exception as e:
            return f"生成回答失败: {str(e)}"

    def invoke(self, input: Any, config: Optional[Dict] = None, **kwargs) -> str:
        """实现Runnable接口，处理LangChain输入格式"""
        if isinstance(input, dict) and "messages" in input:
            messages = input["messages"]
        else:
            messages = [{"role": "user", "content": str(input)}]
        
        return self.__call__(messages,** kwargs)

    def __call__(self, messages: List[Any], temperature: float = 0.7, **kwargs) -> str:
        """调用Kimi聊天API生成回答"""
        # 处理不同格式的消息输入
        processed_messages = []
        for m in messages:
            if isinstance(m, tuple) and len(m) == 2:
                # 支持 (role, content) 元组格式
                processed_messages.append({"role": m[0], "content": m[1]})
            elif isinstance(m, dict):
                # 过滤无效字段，只保留role和content
                role = m.get("role", "user")
                content = m.get("content", "")
                processed_messages.append({"role": role, "content": str(content)})
            else:
                # 默认为用户消息
                processed_messages.append({"role": "user", "content": str(m)})

        payload = {
            "model": self.model,
            "messages": processed_messages,
            "temperature": temperature,
            "stream": False
        }
        
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                data=json.dumps(payload),
                timeout=30
            )
            resp.raise_for_status()
            resp_data = resp.json()
            
            # 检查响应结构
            if "choices" not in resp_data or len(resp_data["choices"]) == 0:
                raise ValueError(f"聊天API响应格式错误: {resp_data}")
            
            return resp_data["choices"][0]["message"]["content"]
        except requests.exceptions.Timeout:
            raise Exception("聊天API调用超时")
        except requests.exceptions.HTTPError as e:
            raise Exception(f"聊天API HTTP错误: {str(e)}")
        except Exception as e:
            raise Exception(f"聊天API调用失败: {str(e)}")

    def predict(self, text: str) -> str:
        return self([{"role": "user", "content": text}])


# -------------------- 辅助函数 --------------------
def create_vector_store(
    docs: List[Dict[str, str]],
    chunk_size: int = 1500,
    chunk_separator: str = "\n",
    save_path: str = "faiss_store.pkl"
) -> FAISS:
    """创建向量存储并保存
    
    Args:
        docs: 文档列表，每个文档需包含"text"和"source"字段
        chunk_size: 文本分片大小
        chunk_separator: 分片分隔符
        save_path: 向量存储保存路径
    
    Returns:
        FAISS向量存储实例
    """
    if not docs:
        raise ValueError("文档列表为空，无法创建向量存储")
        
    # 文本分片
    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        separator=chunk_separator
    )
    split_docs, metadatas = [], []
    for doc in docs:
        doc_text = doc.get("text", "")
        if not doc_text.strip():
            continue  # 跳过空文本
        splits = text_splitter.split_text(doc_text)
        split_docs.extend(splits)
        # 关联元数据（来源信息）
        metadatas.extend([{"source": doc["source"]}] * len(splits))

    # 创建嵌入模型并生成向量
    embeddings = KimiEmbeddings()
    vector_store = FAISS.from_texts(
        texts=split_docs,
        embedding=embeddings,
        metadatas=metadatas
    )
    
    # 保存向量存储（确保目录存在）
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(vector_store, f)
    
    return vector_store

def create_qa_chain(vector_store: FAISS) -> RetrievalQA:
    """创建问答链"""
    # 直接使用ChatKimi实例（已实现Runnable接口）
    return RetrievalQA.from_chain_type(
        llm=ChatKimi(),
        chain_type="stuff",
        retriever=vector_store.as_retriever(),
        return_source_documents=True
    )