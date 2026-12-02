"""Retrieval-Augmented Generation for Tata Play policy documents."""

from pathlib import Path
import sys
import re
from collections import Counter
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import chromadb
import pandas as pd
import mock_llm

from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from llm_client import call_llm


PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICY_DIR = PROJECT_ROOT / "data" / "policies"
EVALUATION_PATH = PROJECT_ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

FALLBACK_ANSWER = "I don't have enough information to answer that."
SIMILARITY_THRESHOLD = 0.32


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks."""
    chunks = []
    start = 0

    while start < len(text):
        chunk = text[start:start + size]
        chunks.append(chunk)

        if start + size >= len(text):
            break

        start += size - overlap

    return chunks


def load_policy_documents(size=400, overlap=60):
    """Load policy files and divide them into configurable chunks."""
    documents = []

    for path in sorted(POLICY_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")

        for index, chunk in enumerate(
            chunk_text(text, size=size, overlap=overlap)
        ):
            documents.append({
                "id": f"{path.stem}_{index}",
                "source": path.name,
                "chunk": index,
                "text": chunk
            })

    return documents


def build_vector_store(documents, collection_name="tataplay_policies"):
    """Build a ChromaDB collection from policy document chunks."""
    client = chromadb.Client()

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    collection.add(
        ids=[doc["id"] for doc in documents],
        documents=[doc["text"] for doc in documents],
        metadatas=[
            {
                "source": doc["source"],
                "chunk": doc["chunk"]
            }
            for doc in documents
        ]
    )

    return client, collection


def retrieve(query, collection, k=3):
    """Retrieve the most relevant policy chunks."""
    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved = []

    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]

        retrieved.append({
            "source": results["metadatas"][0][i]["source"],
            "chunk": results["documents"][0][i],
            "similarity": 1 - distance
        })

    return retrieved


def keyword_baseline(question, documents):
    """Rank policy files using shared keyword counts."""

    def get_words(text):
        words = re.findall(r"[a-z]+", text.lower())

        return [
            word for word in words
            if word not in mock_llm.STOP
        ]

    question_words = Counter(get_words(question))

    file_scores = {}

    for path in sorted(POLICY_DIR.glob("*.txt")):
        document_words = Counter(
            get_words(path.read_text(encoding="utf-8"))
        )

        shared_words = (
            question_words.keys() & document_words.keys()
        )

        score = sum(
            min(question_words[word], document_words[word])
            for word in shared_words
        )

        file_scores[path.name] = score

    ranked_files = sorted(
        file_scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    return ranked_files


def evaluate_keyword_baseline():
    """Evaluate keyword retrieval against the answerable questions."""

    evaluation = pd.read_csv(EVALUATION_PATH)
    documents = load_policy_documents()

    rows = []

    for _, row in evaluation.iterrows():
        expected_file = row["expected_file"]

        if pd.isna(expected_file) or not str(expected_file).strip():
            continue

        ranked_files = keyword_baseline(
            row["question"],
            documents
        )

        predicted_file = ranked_files[0][0]

        rows.append({
            "question": row["question"],
            "expected_file": expected_file,
            "predicted_file": predicted_file,
            "score": ranked_files[0][1],
            "correct": predicted_file == expected_file
        })

    results = pd.DataFrame(rows)

    output_path = OUTPUT_DIR / "keyword_baseline_eval.csv"
    results.to_csv(output_path, index=False)

    correct = int(results["correct"].sum())

    print("\nKEYWORD BASELINE EVALUATION")
    print("Answerable questions:", len(results))
    print("Correct predictions:", correct)
    print(
        "Accuracy:",
        round(correct / len(results) * 100, 2),
        "%"
    )
    print("Saved to:", output_path)

    return results

def evaluate_chunk_size_sensitivity():
    """Evaluate RAG retrieval using smaller 200-character chunks."""
    evaluation = pd.read_csv(EVALUATION_PATH)

    # Rebuild the vector store using 200-character chunks and 30 overlap.
    documents = load_policy_documents(size=200, overlap=30)
    client, small_collection = build_vector_store(
        documents,
        collection_name="tataplay_policies_small"
    )

    print("\nCHUNK-SIZE SENSITIVITY EXPERIMENT")
    print("Chunk size: 200")
    print("Overlap: 30")
    print("Total chunks:", small_collection.count())

    rows = []

    for _, row in evaluation.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        # Retrieve the three most relevant chunks.
        retrieved = retrieve(question, small_collection, k=3)

        top3_hit = any(
            item["source"] == expected_file
            for item in retrieved
        )

        # Generate an answer using the smaller-chunk collection.
        result = answer_question(question, small_collection)
        answer = result["answer"]

        fact_match = (
            str(expected_fact).lower() in answer.lower()
            if pd.notna(expected_fact) and str(expected_fact).strip()
            else False
        )

        rows.append({
            "question": question,
            "expected_file": expected_file,
            "expected_fact": expected_fact,
            "retrieved_sources": "; ".join(
                item["source"] for item in retrieved
            ),
            "top3_hit": top3_hit,
            "grounded_answer": answer,
            "expected_fact_match": fact_match
        })

    results = pd.DataFrame(rows)
    output_path = OUTPUT_DIR / "chunk_size_sensitivity.csv"
    results.to_csv(output_path, index=False)

    answerable = results[
        results["expected_file"].notna()
        & (results["expected_file"].astype(str).str.strip() != "")
    ]

    unanswerable = results[
        results["expected_file"].isna()
        | (results["expected_file"].astype(str).str.strip() == "")
    ]

    print("Answerable questions:", len(answerable))
    print(
        "Correct policy retrieved in top 3:",
        int(answerable["top3_hit"].sum()),
        "/",
        len(answerable)
    )
    print(
        "Grounded answers containing expected fact:",
        int(answerable["expected_fact_match"].sum()),
        "/",
        len(answerable)
    )
    print(
        "Unanswerable questions:",
        len(unanswerable)
    )
    print(
        "Fallback responses:",
        int((unanswerable["grounded_answer"] == FALLBACK_ANSWER).sum())
    )
    print("Saved to:", output_path)

    return results

def evaluate_retrieval(collection):
    """Evaluate top-1 and top-3 retrieval."""
    evaluation = pd.read_csv(EVALUATION_PATH)

    answerable_results = []
    unanswerable_scores = []

    for _, row in evaluation.iterrows():
        results = retrieve(row["question"], collection, k=3)
        expected_file = row["expected_file"]

        if pd.notna(expected_file) and str(expected_file).strip():
            answerable_results.append({
                "expected_file": expected_file,
                "top1_source": results[0]["source"],
                "top1_similarity": results[0]["similarity"],
                "hit_at_3": any(
                    result["source"] == expected_file
                    for result in results
                )
            })
        else:
            unanswerable_scores.append(results[0]["similarity"])

    top1_correct = sum(
        item["top1_source"] == item["expected_file"]
        for item in answerable_results
    )

    top3_correct = sum(
        item["hit_at_3"]
        for item in answerable_results
    )

    scores = [
        item["top1_similarity"]
        for item in answerable_results
    ]

    print("\nRETRIEVAL EVALUATION")
    print("Total questions:", len(evaluation))
    print("Answerable questions:", len(answerable_results))
    print("Top-1 correct:", top1_correct, "/", len(answerable_results))
    print("Top-3 correct:", top3_correct, "/", len(answerable_results))
    print("Minimum similarity:", round(min(scores), 4))
    print("Maximum similarity:", round(max(scores), 4))
    print("Average similarity:", round(sum(scores) / len(scores), 4))

    print("\nUNANSWERABLE QUESTION SIMILARITIES")
    for score in unanswerable_scores:
        print(round(score, 4))

    return answerable_results, unanswerable_scores


def answer_question(question, collection, threshold=SIMILARITY_THRESHOLD):
    """Answer using retrieved policy context or return a safe fallback."""
    results = retrieve(question, collection, k=3)
    best_similarity = results[0]["similarity"]

    if best_similarity < threshold:
        return {
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "similarity": best_similarity
        }

    context_parts = []

    for result in results:
        context_parts.append(
            f'[{result["source"]}]\n{result["chunk"]}'
        )

    context = "\n\n".join(context_parts)

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT\n"
                "Answer the question using only the policy context below. "
                "Do not invent policy details. If the context does not "
                "contain the answer, say that you do not have enough "
                "information to answer."
            )
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n"
                f"QUESTION:\n{question}"
            )
        }
    ]

    response = call_llm(messages)

    return {
        "answer": response,
        "sources": list(dict.fromkeys(
            result["source"] for result in results
        )),
        "similarity": best_similarity
    }


def answer_without_grounding(question):
    """Generate an answer without supplying policy context."""
    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT\n"
                "Answer the subscriber's question directly."
            )
        },
        {
            "role": "user",
            "content": question
        }
    ]

    return call_llm(messages)


def evaluate_rag(collection):
    """Compare grounded and ungrounded answers for all 16 questions."""
    evaluation = pd.read_csv(EVALUATION_PATH)

    mock_llm.reset()

    rows = []

    print("\nFULL RAG EVALUATION")

    for index, row in evaluation.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]

        results = retrieve(question, collection, k=3)

        top1_source = results[0]["source"]
        top1_similarity = results[0]["similarity"]

        if pd.notna(expected_file) and str(expected_file).strip():
            hit_at_3 = any(
                result["source"] == expected_file
                for result in results
            )
        else:
            hit_at_3 = False

        grounded_result = answer_question(question, collection)
        ungrounded_result = answer_without_grounding(question)

        rows.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_result["answer"],
            "ungrounded_answer": ungrounded_result
        })

        print(f"\nQuestion {index + 1}: {question}")
        print("Top-1 source:", top1_source)
        print("Similarity:", round(top1_similarity, 4))
        print("Grounded answer:", grounded_result["answer"])
        print("Ungrounded answer:", ungrounded_result)

    result_df = pd.DataFrame(
        rows,
        columns=[
            "question",
            "expected_file",
            "top1_source",
            "top1_similarity",
            "hit_at_3",
            "grounded_answer",
            "ungrounded_answer"
        ]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "rag_eval.csv"
    result_df.to_csv(output_path, index=False)

    print("\nRAG EVALUATION SUMMARY")
    print("Total questions:", len(result_df))

    answerable = result_df[
        result_df["expected_file"].notna()
    ]

    unanswerable = result_df[
        result_df["expected_file"].isna()
    ]

    grounded_fact_count = 0

    for _, row in answerable.iterrows():
        expected_fact = evaluation.loc[
            evaluation["question"] == row["question"],
            "expected_fact"
        ].iloc[0]

        if pd.notna(expected_fact):
            if str(expected_fact).lower() in row["grounded_answer"].lower():
                grounded_fact_count += 1

    fallback_count = (
        unanswerable["grounded_answer"] == FALLBACK_ANSWER
    ).sum()

    print("Answerable questions:", len(answerable))
    print("Grounded answers containing exact expected fact:",
          grounded_fact_count, "/", len(answerable))
    print("Unanswerable questions:", len(unanswerable))
    print("Correct fallback responses:", fallback_count, "/",
          len(unanswerable))
    print("Ungrounded answers generated:", len(result_df))

    print("Mock API calls:", mock_llm._state["calls"])
    print("Saved evaluation:", output_path)


if __name__ == "__main__":

    documents = load_policy_documents()

    print("Building ChromaDB vector store...")

    client, collection = build_vector_store(documents)

    print("Total policy chunks stored:", collection.count())

    evaluate_retrieval(collection)

    # Test one grounded question.
    print("\nGROUNDED ANSWER TEST")

    question = (
        "My top-up money was deducted but the recharge "
        "did not go through. When will I get it back?"
    )

    result = answer_question(question, collection)

    print("Question:", question)
    print("Answer:", result["answer"])
    print("Sources:", result["sources"])
    print("Similarity:", round(result["similarity"], 4))

    # Test one unanswerable question.
    print("\nUNANSWERABLE QUESTION TEST")

    question = "Can I get a student discount?"

    result = answer_question(question, collection)

    print("Question:", question)
    print("Answer:", result["answer"])
    print("Sources:", result["sources"])
    print("Similarity:", round(result["similarity"], 4))

    # Evaluate all 16 questions.
    evaluate_rag(collection)
    evaluate_keyword_baseline()
    evaluate_chunk_size_sensitivity()
