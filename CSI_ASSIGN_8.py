# Required installations
#!pip install langchain faiss-cpu openai pandas sentence-transformers huggingface_hub langchain_community

from langchain_community.llms import HuggingFaceHub
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import DataFrameLoader
import pandas as pd
from google.colab import userdata
import os

# Load the Hugging Face API token from Colab secrets
os.environ["HUGGINGFACEHUB_API_TOKEN"] = userdata.get("HUGGINGFACEHUB_API_TOKEN")

# 1. Load Dataset
df = pd.read_csv("Training Dataset.csv")  # downloaded from Kaggle
df.fillna("N/A", inplace=True)  # handle missing values

# Convert tabular rows into readable text docs
docs = []
for _, row in df.iterrows():
    text = "\n".join([f"{col}: {row[col]}" for col in df.columns])
    docs.append(text)

# 2. Generate Embeddings
embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

# 3. Create FAISS VectorStore
vector_db = FAISS.from_texts(docs, embedding_model)

# 4. Choose LLM (Flan-T5 via HuggingFaceHub)
llm = HuggingFaceHub(repo_id="google/flan-t5-base", model_kwargs={"temperature": 0.3, "max_length": 512}, task="text2text-generation")

# 5. Create RetrievalQA Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vector_db.as_retriever(search_kwargs={"k": 5}),
    return_source_documents=False
)

# 6. Ask Questions
while True:
    query = input("\nAsk your question (type 'exit' to quit): ")
    if query.lower() == "exit":
        break
    answer = qa_chain.run(query)
    print("Answer:", answer)