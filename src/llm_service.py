# src/llm_service.py
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from src.config import LLM_MODEL_NAME

class LLMService:
    def __init__(self):
        # Temperature 0.2 keeps the formatting natural but the facts strict
        self.llm = ChatOllama(model=LLM_MODEL_NAME, temperature=0.2)

    def generate_response(self, context_text: str, student_query: str) -> str:
        """
        Answers any student question accurately based entirely on the dynamic 
        chunks passed in from the vector database.
        """
        system_instruction = (
            "You are a factual, knowledgeable history tutor.\n"
            "Your goal is to answer the student's question accurately using only the verified facts from the textbook context below.\n\n"
            "RETRIEVED TEXTBOOK CONTEXT:\n"
            "--- START ---\n"
            "{context_text}\n"
            "--- END ---\n\n"
            "STRICT RULES:\n"
            "1. Base your answer completely on the provided context.\n"
            "2. If the context does not contain the answer, say 'I cannot find that specific detail in our primary textbook material.'\n"
            "3. Keep your explanation clear, direct, and concise."
        )

        prompt_template = ChatPromptTemplate.from_messages([
            ("system", system_instruction),
            ("human", "{student_query}")
        ])

        prompt_chain = prompt_template | self.llm
        response = prompt_chain.invoke({
            "context_text": context_text,
            "student_query": student_query
        })
        return response.content