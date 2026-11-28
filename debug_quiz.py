"""
Run this script directly to debug quiz generation.
Usage: python debug_quiz.py
"""
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = "openai/gpt-oss-120b"

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Minimal test prompt
prompt = """Output ONLY a valid JSON array. No explanation, no markdown, no code fences.

[
  {
    "question": "What is 2+2?",
    "options": ["A. 3", "B. 4", "C. 5", "D. 6"],
    "answer": "B",
    "explanation": "2+2 equals 4."
  }
]

Now output a JSON array with 2 easy multiple-choice questions about Python programming.
Output ONLY the JSON array, nothing else."""

print("Sending request to Groq...\n")
response = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": prompt}],
    temperature=0.4,
    max_tokens=1024,
)

raw = response.choices[0].message.content
print("=== RAW RESPONSE ===")
print(raw)
print("=== END RESPONSE ===")
print(f"\nResponse length: {len(raw)} chars")
