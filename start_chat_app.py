import pickle
from langchain.prompts.prompt import PromptTemplate
from langchain_community.chat_models import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain

# Prompt 用于将上下文问题改写为独立问题（保留原功能）
_template = """Given the following conversation and a follow up question, 
rephrase the follow up question to be a standalone question.
Chat History:
{chat_history}
Follow Up Input: {question}
Standalone question:"""
CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template(_template)

# Prompt 用于生成回答
template = """You are an AI assistant for answering questions about machine learning
and technical blog posts. You are given the following extracted parts of 
a long document and a question. Provide a conversational answer.
If you don't know the answer, just say "Hmm, I'm not sure.".
Don't try to make up an answer. If the question is not about
machine learning or technical topics, politely inform them that you are tuned
to only answer questions about machine learning and technical topics.
Question: {question}
=========
{context}
=========
Answer in Markdown:"""
QA_PROMPT = PromptTemplate(template=template, input_variables=["question", "context"])


def get_chain(vectorstore):
    # 使用 ChatAnywhere 的 ChatOpenAI
    llm = ChatOpenAI(
        temperature=0,
        model_name="gpt-3.5-turbo",
        openai_api_key="sk-2VHtNkY4eRcRgsQ1VHtXVBcyNx2xXi2gQINTs2fgOUlzeo9l",
        openai_api_base="https://api.chatanywhere.org/v1",
        verbose=True
    )

    # 创建 ConversationalRetrievalChain，并返回源文档
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm,
        retriever=vectorstore.as_retriever(),
        return_source_documents=True,
        condense_question_prompt=CONDENSE_QUESTION_PROMPT,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT}
    )
    return qa_chain


if __name__ == "__main__":
    with open("faiss_store.pkl", "rb") as f:
        vectorstore = pickle.load(f)

    qa_chain = get_chain(vectorstore)
    chat_history = []

    print("Chat with the Paepper.com bot (type 'exit' to quit):")
    while True:
        question = input("Your question: ")
        if question.lower() in ["exit", "quit"]:
            break

        result = qa_chain({"question": question, "chat_history": chat_history})

        # 添加历史记录
        chat_history.append((question, result["answer"]))

        # 获取答案和源文档 URL
        answer = result["answer"]
        source_docs = result.get("source_documents", [])
        sources = [doc.metadata.get("source", "Unknown") for doc in source_docs]

        print(f"AI: {answer}")
        print(f"Sources: {sources}\n")
