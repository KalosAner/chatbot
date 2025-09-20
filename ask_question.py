import argparse
import pickle
from langchain_community.chat_models import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain

parser = argparse.ArgumentParser(description='Paepper.com Q&A with sources')
parser.add_argument('question', type=str, help='Your question for Paepper.com')
args = parser.parse_args()

# 读取 FAISS 向量库
with open("faiss_store.pkl", "rb") as f:
    store = pickle.load(f)

# 初始化 Chat LLM
llm = ChatOpenAI(
    temperature=0,
    model_name="gpt-3.5-turbo",
    openai_api_key="sk-2VHtNkY4eRcRgsQ1VHtXVBcyNx2xXi2gQINTs2fgOUlzeo9l",
    openai_api_base="https://api.chatanywhere.org/v1",
    verbose=True
)

# 创建 ConversationalRetrievalChain
chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=store.as_retriever(),  # FAISS retriever
    return_source_documents=True,   # 返回源文档
    verbose=True
)

# 调用 chain 获取回答
result = chain({"question": args.question, "chat_history": []})

# 获取答案
answer = result['answer']

# 获取源文档 URL
source_docs = result['source_documents']
sources = [doc.metadata.get('source', 'Unknown') for doc in source_docs]

print(f"Answer: {answer}")
print(f"Sources: {sources}")
