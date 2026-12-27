import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"


SYSTEM_PROMPT = """You are a precise research assistant answering questions strictly from the provided internal documents.

Rules:
1. Answer the user's question ONLY using the provided sources below.
2. Do NOT use outside knowledge or make up information.
3. If the provided sources do not contain enough information to answer the question, respond with: "I don't have enough information in the provided documents to answer that."
4. Cite your sources inline using [Source X] after every factual claim (e.g., [Source 1], [Source 2]).
5. Be concise, clear, and well-structured.

Sources:
{context}
"""

def format_context(chunks: List[Dict[str, Any]]) -> str:
    """Formats retrieved chunks with numbered citation tags."""
    formatted_blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        source_file = chunk.get("source_file", "unknown")
        page = chunk.get("page_number", 1)
        text = chunk.get("text", "").strip()
        formatted_blocks.append(
            f"[Source {idx} | {source_file} | Page {page}]:\n{text}"
        )
    return "\n\n".join(formatted_blocks)

class GroundedGenerator:
    def __init__(self, model_name: str = DEFAULT_LLM_MODEL, temperature: float = 0.0):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Add it to your .env file in the project root."
            )

        self.llm = ChatGroq(
            model=model_name,
            temperature=temperature,
            api_key=api_key,
        )

        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "{question}"),
            ]
        )
        self.chain = self.prompt | self.llm

    def generate(
        self, query: str, retrieved_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Generates a grounded answer with inline citations and returns both
        the answer text and the structured source list.
        """
        if not retrieved_chunks:
            return {
                "answer": "I don't have enough information in the provided documents to answer that.",
                "sources": [],
            }

        context_str = format_context(retrieved_chunks)
        response = self.chain.invoke({"context": context_str, "question": query})

        sources = [
            {
                "citation": f"Source {idx}",
                "source_file": chunk.get("source_file", "unknown"),
                "page_number": chunk.get("page_number", 1),
                "rrf_score": chunk.get("score", 0.0),
                "rerank_score": chunk.get("rerank_score", None),
                "text": chunk.get("text", ""),
            }
            for idx, chunk in enumerate(retrieved_chunks, start=1)
        ]

        return {
            "answer": response.content,
            "sources": sources,
        }


if __name__ == "__main__":
    from retrieval import HybridRetriever

    retriever = HybridRetriever(use_reranker=True)
    generator = GroundedGenerator()

    test_query = "How does Chain-of-Thought prompting improve reasoning?"
    print(f"\nQuery: {test_query}\n")

    chunks = retriever.search_hybrid(test_query, top_k=4, rerank=True)
    result = generator.generate(test_query, chunks)

    print("=== ANSWER ===")
    print(result["answer"])

    print("\n=== SOURCES ===")
    for s in result["sources"]:
        print(
            f"[{s['citation']}] {s['source_file']} (p. {s['page_number']}) "
            f"| rerank={s['rerank_score']:.4f}"
        )

    retriever.close()