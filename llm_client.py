"""
Groq API wrapper for answer generation and quiz generation.
"""

import json
import os
import re

from groq import Groq
from dotenv import load_dotenv

load_dotenv()

MODEL = "openai/gpt-oss-120b"  # Free tier available on Groq


def _get_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Please add it to your .env file."
        )
    return Groq(api_key=api_key)


def answer_question(question: str, context_chunks: list[dict]) -> str:
    """
    Answer a question strictly from the provided context chunks.
    Returns a plain-text answer string.
    """
    if not context_chunks:
        return "No relevant content was found in the document to answer this question."

    context_text = "\n\n".join(
        f"[Page {c['page']}]: {c['text']}" for c in context_chunks
    )

    prompt = f"""You are a helpful study assistant. Answer the user's question using ONLY the context excerpts provided below.
If the answer cannot be found in the context, say: "The document does not contain sufficient information to answer this question."
Do not use any external knowledge.

--- CONTEXT ---
{context_text}
--- END CONTEXT ---

Question: {question}

Answer:"""

    client = _get_client()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=512,
    )
    return response.choices[0].message.content.strip()


def generate_quiz(
    context_chunks: list[dict],
    num_questions: int,
    difficulty: str,
) -> list[dict]:
    """
    Generate a multiple-choice quiz from context chunks.

    Returns a list of question dicts:
        {
            "question": str,
            "options": [str, str, str, str],   # A, B, C, D
            "answer": str,                      # "A", "B", "C", or "D"
            "explanation": str,
        }
    """
    if not context_chunks:
        raise ValueError("No context available to generate a quiz.")

    context_text = "\n\n".join(
        f"[Page {c['page']}]: {c['text'][:400]}" for c in context_chunks
    )

    prompt = f"""You are an expert educator creating a {difficulty.lower()}-difficulty quiz.
Using ONLY the context excerpts below, generate exactly {num_questions} multiple-choice questions.

Rules:
- Each question must have exactly 4 options labeled A, B, C, D.
- Indicate the correct answer letter (just the letter: A, B, C, or D).
- Include a one-sentence explanation referencing the document content.
- Do NOT use any knowledge outside the provided context.
- Output ONLY the raw JSON array. No explanation, no markdown, no code fences, no commentary before or after.
- Do not include trailing commas in the JSON.

Required JSON format (output this and nothing else):
[
  {{
    "question": "...",
    "options": ["A. ...", "B. ...", "C. ...", "D. ..."],
    "answer": "A",
    "explanation": "..."
  }}
]

--- CONTEXT ---
{context_text}
--- END CONTEXT ---

Output the JSON array for {num_questions} {difficulty.lower()}-difficulty questions:"""

    client = _get_client()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
        max_tokens=4096,
    )

    raw = response.choices[0].message.content.strip()
    return _parse_quiz_json(raw)


def _parse_quiz_json(raw: str) -> list[dict]:
    """Extract and parse the JSON array from LLM output robustly."""
    # Strip markdown code fences
    raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

    # Find the first '[' and last ']'
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end == -1:
        raise ValueError(f"Could not find JSON array in LLM response:\n{raw[:500]}")

    json_str = raw[start : end + 1]

    # Fix common JSON issues the LLM produces:
    # 1. Remove trailing commas before ] or }
    json_str = re.sub(r",\s*([}\]])", r"\1", json_str)
    # 2. Replace smart/curly quotes with straight quotes
    json_str = json_str.replace("\u201c", '"').replace("\u201d", '"')
    json_str = json_str.replace("\u2018", "'").replace("\u2019", "'")
    # 3. Remove any control characters except standard whitespace
    json_str = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", json_str)

    try:
        questions = json.loads(json_str)
    except json.JSONDecodeError as e:
        # Last resort: try to extract individual question objects
        questions = _extract_questions_fallback(json_str)
        if not questions:
            raise ValueError(f"JSON parse failed: {e}\n\nRaw snippet:\n{json_str[:600]}")

    # Validate and normalise structure
    validated = []
    for q in questions:
        if not isinstance(q, dict):
            continue
        if not all(k in q for k in ("question", "options", "answer", "explanation")):
            continue
        # Ensure options is a list of 4 items
        if not isinstance(q["options"], list) or len(q["options"]) != 4:
            continue
        # Normalise answer to a single uppercase letter
        answer = str(q["answer"]).strip().upper()
        if len(answer) > 1:
            answer = answer[0]
        if answer not in ("A", "B", "C", "D"):
            continue
        q["answer"] = answer
        validated.append(q)

    if not validated:
        raise ValueError("No valid questions could be parsed from the LLM response.")

    return validated


def _extract_questions_fallback(json_str: str) -> list[dict]:
    """Try to extract individual {...} objects when the full array parse fails."""
    questions = []
    depth = 0
    start = None
    for i, ch in enumerate(json_str):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                fragment = json_str[start : i + 1]
                # Fix trailing commas inside this fragment too
                fragment = re.sub(r",\s*([}\]])", r"\1", fragment)
                try:
                    questions.append(json.loads(fragment))
                except json.JSONDecodeError:
                    pass
                start = None
    return questions
