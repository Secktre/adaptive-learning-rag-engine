# src/ingestor.py
import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class AdaptiveIngestor:
    def __init__(self, library_dir="library"):
        self.library_dir = library_dir
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

    def process_library_to_chunks(self) -> list:
        """
        Scans the library directory dynamically. Processes every text file found
        and injects the filename as a metadata filter tag.
        """
        if not os.path.exists(self.library_dir):
            os.makedirs(self.library_dir)
            print(f"📁 Created empty library directory at '{self.library_dir}/'. Drop your textbook .txt files here.")
            return []

        all_chunks = []
        # Loop through whatever text files exist in the folder dynamically
        for filename in os.listdir(self.library_dir):
            if filename.endswith(".txt"):
                file_path = os.path.join(self.library_dir, filename)
                
                # Derive a clean topic name from the file name (e.g., "The_American_Civil_War" -> "The American Civil War")
                topic_name = os.path.splitext(filename)[0].replace("_", " ")
                
                print(f"📖 Ingesting: {topic_name} ({filename})...")
                
                with open(file_path, "r", encoding="utf-8") as f:
                    raw_text = f.read()
                
                # Wrap text and inject agnostic metadata tags for advanced filtering later
                parent_doc = Document(
                    page_content=raw_text,
                    metadata={
                        "source_file": filename,
                        "topic": topic_name
                    }
                )
                
                file_chunks = self.text_splitter.split_documents([parent_doc])
                all_chunks.extend(file_chunks)
                
        return all_chunks

if __name__ == "__main__":
    print("🧪 Verifying Agnostic Library Scanner...")
    ingestor = AdaptiveIngestor()
    fragments = ingestor.process_library_to_chunks()
    print(f"\n✅ Total active library fragments compiled into memory: {len(fragments)}")