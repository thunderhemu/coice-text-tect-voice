import os
import logging
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

logger = logging.getLogger("RAG_ENGINE")


class RAGEngine:
    def __init__(self):
        logger.info("Initializing RAG Engine...")
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        self.db = chromadb.PersistentClient(path="vectorstore")
        self.collection = self.db.get_or_create_collection(
            name="pdf_chunks",
            embedding_function=embedding_functions.OpenAIEmbeddingFunction(
                api_key=os.getenv("OPENAI_API_KEY"),
                model_name="text-embedding-3-large",
            ),
        )

    def search(self, query: str) -> str:
        try:
            logger.info(f"RAG search for query: {query}")
            results = self.collection.query(
                query_texts=[query],
                n_results=5
            )
            docs = results.get("documents", [[]])[0]
            logger.info(f"Retrieved {len(docs)} chunks from vector store.")
            return "\n\n".join(docs)
        except Exception:
            logger.exception("RAG search failed.")
            return ""

    def generate_answer(self, question: str, context: str) -> str:
        try:
            prompt = f"""
You are a helpful assistant.

Use ONLY the following context to answer the user question.

CONTEXT:
{context}

QUESTION:
{question}
"""
            logger.debug(f"Prompt (first 300 chars): {prompt[:300]}")

            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
            )

            # Correct SDK usage
            answer = response.choices[0].message.content
            logger.info(f"LLM answer length: {len(answer)}")
            return answer

        except Exception:
            logger.exception("LLM generation failed.")
            return "Error generating answer"
