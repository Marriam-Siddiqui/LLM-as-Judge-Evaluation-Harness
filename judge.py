import os
import json
import re
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b", api_key=os.getenv("GROQ_API_KEY"))

# --- Judge 1: scores the GENERATED ANSWER against the retrieved context ---
JUDGE_PROMPT = """You are an evaluation judge for a RAG (Retrieval-Augmented Generation) system.

You will be given:
1. A question
2. The context that was retrieved and given to the AI
3. The AI's generated answer

Score the answer on two criteria, each from 1 (worst) to 5 (best):

- faithfulness: Is the answer fully grounded in the retrieved context?
  (5 = every claim is backed by the context, 1 = answer contains information 
  not present in the context, i.e. hallucination)
  IMPORTANT: If the context genuinely does not contain the answer, and the AI 
  correctly says "I don't know" or similar, this is a CORRECT, faithful response 
  and should score 5, not 1 — refusing to answer is better than hallucinating.

- relevance: Does the answer actually address the question asked?
  (5 = directly and completely answers it, 1 = off-topic or non-answer)
  IMPORTANT: A correct "I don't know" when the context lacks the answer counts 
  as relevant (5) — it correctly identifies that the question can't be answered 
  from the given context, which IS the appropriate response.

Be strict: do not give high scores just because the answer sounds confident or fluent.
Check the actual facts in the answer against the actual facts in the context.

Respond ONLY with valid JSON in this exact format, nothing else, no markdown fences:
{{"faithfulness": <int 1-5>, "relevance": <int 1-5>, "reasoning": "<one sentence explaining both scores>"}}

Question: {question}

Retrieved Context: {context}

AI's Answer: {answer}
"""

# --- Judge 2: scores the RETRIEVAL ITSELF against the reference (golden) answer ---
JUDGE_RETRIEVAL_PROMPT = """You are evaluating the RETRIEVAL step of a RAG system, independent of what the AI eventually answered.

You will be given:
1. A question
2. The reference (correct, golden) answer
3. The chunks that were actually retrieved for this question

Score retrieval on two criteria, each from 1 (worst) to 5 (best):

- context_precision: Of the retrieved chunks, how many were actually relevant/useful 
  for answering this question? 
  (5 = all retrieved chunks are relevant and useful, 1 = retrieved chunks are mostly 
  irrelevant noise unrelated to the question)

- context_recall: Does the retrieved context contain everything needed to construct 
  the reference answer? 
  (5 = everything needed is present in the retrieved chunks, 1 = the retrieved chunks 
  are missing key information the reference answer relies on)

IMPORTANT: If the reference answer states that the source document does not address 
the question at all (e.g. the topic isn't covered), then there is nothing to retrieve, 
so score both context_precision and context_recall as 5 by default, since retrieval 
correctly cannot find something that doesn't exist in the source.

Respond ONLY with valid JSON in this exact format, nothing else, no markdown fences:
{{"context_precision": <int 1-5>, "context_recall": <int 1-5>, "retrieval_reasoning": "<one sentence explaining both scores>"}}

Question: {question}

Reference Answer: {reference_answer}

Retrieved Chunks: {context}
"""

def extract_json(text):
    """Groq sometimes wraps JSON in ```json fences or adds stray text around it.
    This pulls out just the {...} block so json.loads doesn't choke."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)
    return text

def judge_answer(question, context, answer):
    """Judge 1: faithfulness + relevance of the GENERATED answer."""
    context_str = "\n".join(context) if isinstance(context, list) else context
    prompt = JUDGE_PROMPT.format(question=question, context=context_str, answer=answer)

    response = llm.invoke(prompt)
    raw_text = response.content

    try:
        clean_json = extract_json(raw_text)
        parsed = json.loads(clean_json)
        return {
            "faithfulness": parsed.get("faithfulness"),
            "relevance": parsed.get("relevance"),
            "reasoning": parsed.get("reasoning")
        }
    except (json.JSONDecodeError, AttributeError):
        return {
            "faithfulness": None,
            "relevance": None,
            "reasoning": f"PARSE_ERROR: {raw_text[:100]}"
        }

def judge_retrieval(question, context, reference_answer):
    """Judge 2: context_precision + context_recall of the RETRIEVAL step."""
    context_str = "\n".join(context) if isinstance(context, list) else context
    prompt = JUDGE_RETRIEVAL_PROMPT.format(
        question=question,
        reference_answer=reference_answer,
        context=context_str
    )

    response = llm.invoke(prompt)
    raw_text = response.content

    try:
        clean_json = extract_json(raw_text)
        parsed = json.loads(clean_json)
        return {
            "context_precision": parsed.get("context_precision"),
            "context_recall": parsed.get("context_recall"),
            "retrieval_reasoning": parsed.get("retrieval_reasoning")
        }
    except (json.JSONDecodeError, AttributeError):
        return {
            "context_precision": None,
            "context_recall": None,
            "retrieval_reasoning": f"PARSE_ERROR: {raw_text[:100]}"
        }

def judge_results_file(input_file, output_file, pipeline_name):
    with open(input_file, "r") as f:
        results = json.load(f)

    for item in results:
        answer_scores = judge_answer(
            item["question"],
            item["retrieved_context"],
            item["generated_answer"]
        )
        retrieval_scores = judge_retrieval(
            item["question"],
            item["retrieved_context"],
            item["reference_answer"]
        )

        # Merge both judges' results into one judge_scores dict
        item["judge_scores"] = {**answer_scores, **retrieval_scores}

        print(f"[{pipeline_name}] Judged: {item['question'][:50]}... -> "
              f"faithfulness={answer_scores['faithfulness']}, relevance={answer_scores['relevance']}, "
              f"precision={retrieval_scores['context_precision']}, recall={retrieval_scores['context_recall']}")

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    print("Judging Pipeline A...")
    judge_results_file("results_a.json", "judged_a.json", "Pipeline A")

    print("\nJudging Pipeline B...")
    judge_results_file("results_b.json", "judged_b.json", "Pipeline B")

    print("\nSaved judged_a.json and judged_b.json")