import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from ragas.run_config import RunConfig
from src.generation import GroundedGenerator, DEFAULT_LLM_MODEL
from src.retrieval import HybridRetriever

load_dotenv()

GOLDEN_DATASET = [
    {
        "question": "How does Chain-of-Thought prompting improve reasoning in language models?",
        "ground_truth": "Chain-of-Thought prompting encourages language models to generate intermediate reasoning steps before giving a final answer, which significantly improves performance on arithmetic, symbolic, and commonsense reasoning tasks, especially in sufficiently large models.",
    },
    {
        "question": "What are the two model architectures proposed in the Word2Vec paper?",
        "ground_truth": "The Word2Vec paper proposes the Continuous Bag-of-Words (CBOW) model and the Continuous Skip-gram model for computing continuous vector representations of words.",
    },
    {
        "question": "How does the Transformer replace recurrence and convolutions?",
        "ground_truth": "The Transformer relies entirely on self-attention mechanisms to draw global dependencies between input and output, eliminating recurrence and convolutions.",
    },
    {
        "question": "What are the two pre-training tasks used in BERT?",
        "ground_truth": "BERT is pre-trained using Masked Language Modeling (MLM) and Next Sentence Prediction (NSP).",
    },
    {
        "question": "What is the main advantage of multi-head attention in the Transformer?",
        "ground_truth": "Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions.",
    },
]

def get_ragas_models():
    """Returns free Groq LLM + local HuggingFace embeddings wrapped for Ragas."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env")

    judge_llm = LangchainLLMWrapper(
        ChatGroq(model="openai/gpt-oss-20b", temperature=0.0, max_tokens= 4096, api_key=api_key)
    )
    eval_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    )
    return judge_llm, eval_embeddings


def evaluate_mode(
    mode: str,
    retriever: HybridRetriever,
    generator: GroundedGenerator,
    judge_llm,
    eval_embeddings,
    top_k: int = 4,
) -> Dict[str, Any]:
    """Runs the golden dataset through a specific retrieval mode and scores it with Ragas."""
    print(f"\n=== Running mode: {mode} ===")
    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}

    

    for item in GOLDEN_DATASET:
        q = item["question"]
        if mode == "dense_only":
            chunks = retriever.search_dense(q, top_k=top_k)
        elif mode == "hybrid":
            chunks = retriever.search_hybrid(q, top_k=top_k, rerank=False)
        elif mode == "hybrid_rerank":
            chunks = retriever.search_hybrid(q, top_k=top_k, rerank=True)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        result = generator.generate(q, chunks)
        rows["question"].append(q)
        rows["answer"].append(result["answer"])
        rows["contexts"].append([c["text"] for c in chunks])
        rows["ground_truth"].append(item["ground_truth"])

    dataset = Dataset.from_dict(rows)
    run_config = RunConfig(max_workers=1, timeout=120, max_retries=1)
    answer_relevancy.strictness = 1
    scores = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=eval_embeddings,
        run_config=run_config
    )
    return scores.to_pandas().mean(numeric_only=True).to_dict()


if __name__ == "__main__":
    retriever = HybridRetriever(use_reranker=True)
    generator = GroundedGenerator(model_name = "openai/gpt-oss-20b")
    judge_llm, eval_embeddings = get_ragas_models()

    modes = ["hybrid_rerank"]
    summary = {}

    for mode in modes:
        summary[mode] = evaluate_mode(
            mode, retriever, generator, judge_llm, eval_embeddings, top_k=4
        )

    print("\n================ ABLATION RESULTS ================")
    print(f"{'Mode':<16} {'Faithful':<10} {'Relevancy':<10} {'Precision':<10} {'Recall':<10}")
    print("-" * 58)
    for mode, m in summary.items():
        print(
            f"{mode:<16} "
            f"{m.get('faithfulness', 0):<10.3f} "
            f"{m.get('answer_relevancy', 0):<10.3f} "
            f"{m.get('context_precision', 0):<10.3f} "
            f"{m.get('context_recall', 0):<10.3f}"
        )

    retriever.close()
