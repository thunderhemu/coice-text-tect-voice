import os
import logging
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions

logger = logging.getLogger("PDF_LOADER")


class PDFLoader:
    def __init__(self):
        logger.info("Initializing Chroma vector store...")
        self.db = chromadb.PersistentClient(path="vectorstore")
        self.collection = self.db.get_or_create_collection(
            name="pdf_chunks",
            embedding_function=embedding_functions.OpenAIEmbeddingFunction(
                api_key=os.getenv("OPENAI_API_KEY"),
                model_name="text-embedding-3-large",
            ),
        )
        logger.info("Chroma initialized.")

    def chunk_text(self, text: str, chunk_size: int = 800):
        words = text.split()
        chunks = [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
        logger.info(f"Created {len(chunks)} chunks.")
        return chunks

    def index_pdfs(self, folder: str = "pdfs"):
        if not os.path.exists(folder):
            logger.warning(f"PDF folder '{folder}' does not exist. Skipping indexing.")
            return

        files = [f for f in os.listdir(folder) if f.lower().endswith(".pdf")]
        if not files:
            logger.warning("No PDF files found in 'pdfs'.")
            return

        for file in files:
            path = os.path.join(folder, file)
            logger.info(f"Reading PDF: {path}")

            try:
                reader = PdfReader(path)
                pages_text = [
                    (page.extract_text() or "")
                    for page in reader.pages
                ]
                full_text = "\n".join(pages_text)

                if not full_text.strip():
                    logger.warning(f"No text extracted from {file}")
                    continue

                chunks = self.chunk_text(full_text)
                ids = [f"{file}_{i}" for i in range(len(chunks))]

                logger.info(f"Adding {len(chunks)} chunks from {file} to Chroma...")
                self.collection.add(ids=ids, documents=chunks)
                logger.info(f"Finished indexing {file}")

            except Exception:
                logger.exception(f"Failed to index PDF: {file}")
