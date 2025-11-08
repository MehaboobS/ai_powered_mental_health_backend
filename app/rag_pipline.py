import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.embeddings.base import Embeddings
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv


# ✅ Custom embedding wrapper
class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        load_dotenv();

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors = self.model.encode(texts, convert_to_numpy=True)
        return vectors.tolist()

    def embed_query(self, text: str) -> List[float]:
        vector = self.model.encode([text], convert_to_numpy=True)
        return vector[0].tolist()


# ✅ RAG Pipeline
class RigPipeline:
    def __init__(self):
        self.embedding_function = SentenceTransformerEmbeddings()
        self.vectorstore = None
        self.retriever = None
        self.chunks = []

        # 🧩 Prompt Template
        self.template = """
You are an AI assistant trained in mental health support. 
Use the provided context to answer the question empathetically, factually, and clearly.
If you cannot find an answer, say "I don't know." Never make up information.
And Also dont mention in the responce as Based on the provided context.
There will be an additional instruction based on the user's emotion.
if emotion is neutral respond normally.
if emotion is negative (like sad, angry, fearful etc) respond with empathy and sensitivity.
if emotion is positive (like happy, excited etc) respond with enthusiasm.
if the expression is neutral respond normally.
if the expression is negative (like sad, angry, fearful etc) respond with empathy and sensitivity
if the expression is positive (like happy, excited etc) respond with enthusiasm.
Context:
{context}

Question:
{question}

Answer:
"""
        self.prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=self.template,
        )

        # 🤖 LLM setup (DeepSeek)
        self.llm = HuggingFaceEndpoint(
            repo_id="deepseek-ai/DeepSeek-V3-0324", task="text-generation"
        )
        self.chat_model = ChatHuggingFace(llm=self.llm)

    # ✅ Load and preprocess PDF
    def load_pdf(self, file_path: str):
        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            text = " ".join([d.page_content for d in documents])

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, chunk_overlap=200
            )
            self.chunks = text_splitter.split_text(text)

            # Create vectorstore and retriever
            self.vectorstore = FAISS.from_texts(
                texts=self.chunks, embedding=self.embedding_function
            )
            self.retriever = self.vectorstore.as_retriever(
                search_type="mmr", search_kwargs={"k": 3, "lambda_mult": 0.5}
            )

            print("✅ PDF retriever successfully initialized.")

        except Exception as e:
            print(f"❌ Error loading PDF: {e}")

    # ✅ Handle user queries
    def answer(self, question: str, emotion: str = "neutral",expression: str = "neutral") -> str:
        if not self.retriever:
            return "Retriever not initialized. Please reload the document."
        question+=f"emotion of the user is {emotion}."
        question+=f"facial expression of the user is {expression}."
        retrieved_docs = self.retriever.invoke(question)
        if not retrieved_docs:
            return "I couldn't find relevant information in the document."

        context = "\n\n".join([doc.page_content for doc in retrieved_docs])
        tone_instruction = f"The user seems {emotion.lower()}. Respond with empathy and sensitivity." \
        if emotion.lower() != "neutral" else "Respond normally."

        final_prompt = f"{tone_instruction}\n\n{self.prompt.format(context=context, question=question)}"
        response = self.chat_model.invoke(final_prompt)
        return response
