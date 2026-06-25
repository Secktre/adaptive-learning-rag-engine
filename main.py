# main.py
import sys
import os
from src.config import ensure_environment
from src.ingestor import AdaptiveIngestor
from src.vector_service import VectorService
from src.llm_service import LLMService

def run_agnostic_rag_system():
    print("🚀 Booting Agnostic Multi-Textbook RAG Engine...")
    ensure_environment()
    
    ingestor = AdaptiveIngestor()
    vector_service = VectorService()
    llm_service = LLMService()
    
    # 1. Look dynamically at what files are on disk and compile them
    try:
        chunks = ingestor.process_library_to_chunks()
        if not chunks:
            print("\n⚠️ The library is currently empty. Drop a text file (.txt) into the 'library/' folder and rerun.")
            sys.exit(0)
            
        vector_service.build_or_load_vector_store(chunks=chunks)
    except Exception as e:
        print(f"❌ Core Pipeline Compilation Failed: {e}")
        sys.exit(1)
        
    # 2. Extract a unique list of active topics from our text files for the UI
    active_files = [f for f in os.listdir("library") if f.endswith(".txt")]
    inventory = [f.replace("_", " ").replace(".txt", "") for f in active_files]
    
    print("\n" + "="*60)
    print("🏛️ MULTI-TEXTBOOK KNOWLEDGE BASE - AGNOSTIC RAG TERMINAL")
    print("="*60)
    print("Current Local Inventory Indexed:")
    for book in inventory:
        print(f" 📘 {book}")
    print("\n[System Note]: You can ask questions spanning ANY of these topics.")
    print("Type 'exit' to terminate the session.")
    print("="*60)

    # 3. Open conversational loop
    while True:
        student_query = input("\n👤 Ask any historical or factual question: ").strip()
        
        if student_query.lower() == "exit":
            print("\n👋 Closing terminal session. Inventory saved locally.")
            break
            
        if not student_query:
            continue
            
        print("🔍 Searching across entire vector corpus index...")
        retrieved_fragments = vector_service.similarity_search(query=student_query, k=3)
        
        # Build the grounding frame and display which source files the context came from!
        context_blocks = []
        sources_used = set()
        for doc in retrieved_fragments:
            context_blocks.append(doc.page_content)
            sources_used.add(doc.metadata.get("topic", "Unknown Document"))
            
        context = "\n\n".join(context_blocks)
        sources_str = ", ".join(sources_used)
        
        print(f"📋 Context retrieved dynamically from: [{sources_str}]")
        print("🤖 Processing context boundaries through local LLM...")
        
        answer = llm_service.generate_response(context_text=context, student_query=student_query)
        
        print("\n🎓 SYSTEM ANSWER:")
        print(answer)
        print("\n" + "-"*40)

if __name__ == "__main__":
    run_agnostic_rag_system()