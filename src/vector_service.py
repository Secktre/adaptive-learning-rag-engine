# src/vector_service.py
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import VECTOR_DB_DIR, EMBEDDING_MODEL_NAME
from src.ingestor import AdaptiveIngestor

class VectorService:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        self.vector_store = None

    def build_or_load_vector_store(self, chunks: list = None) -> Chroma:
        """Indexes an arbitrary collection of chunks into local binary storage."""
        if chunks:
            print(f"🗄️ Vector DB: Indexing {len(chunks)} agnostic chunks into storage...")
            # We explicitly force an overwrite/refresh of the database index
            self.vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=VECTOR_DB_DIR
            )
            print("💾 Vector DB: Binary storage compilation complete.")
        else:
            self.vector_store = Chroma(
                persist_directory=VECTOR_DB_DIR,
                embedding_function=self.embeddings
            )
        return self.vector_store

    def similarity_search(self, query: str, k: int = 3) -> list:
        """Searches the entire indexed library corpus for relevant context chunks."""
        if not self.vector_store:
            self.build_or_load_vector_store()
        return self.vector_store.similarity_search(query=query, k=k)

if __name__ == "__main__":
    print("🧪 Re-compiling entire localized database index from library...")
    ingestor = AdaptiveIngestor()
    chunks = ingestor.process_library_to_chunks()
    
    service = VectorService()
    service.build_or_load_vector_store(chunks=chunks)