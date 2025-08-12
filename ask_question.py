import sys
import pickle
from kimi import create_vector_store, create_qa_chain
from crawl import fetch_strikingly_docs
from langchain.text_splitter import CharacterTextSplitter

def main():
    if len(sys.argv) < 2:
        print("用法: python ask_question.py [你的问题]")
        return
    
    question = " ".join(sys.argv[1:])
    print("问题:", question)
    
    # 加载向量存储（若未构建先运行构建流程）
    try:
        with open("faiss_store.pkl", "rb") as f:
            vector_store = pickle.load(f)
    except FileNotFoundError:
        print("未找到向量存储文件，正在构建...")
        docs = fetch_strikingly_docs()
        vector_store = create_vector_store(docs)
    
    qa_chain = create_qa_chain(vector_store)
    # 修改这行
    result = qa_chain.invoke({"query": question})
    
    print("\n答案:", result["result"])
    print("\n来源:")
    for doc in result["source_documents"]:
        print(f"- {doc.metadata['source']}")

if __name__ == "__main__":
    main()