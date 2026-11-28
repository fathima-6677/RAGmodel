"""
Full pipeline debug - run with: python debug_full.py
"""
from dotenv import load_dotenv
load_dotenv()

print("Step 1: Testing imports...")
from pdf_processor import extract_text_from_pdf, chunk_pages
from vector_store import VectorStore
from llm_client import generate_quiz
print("  OK\n")

print("Step 2: Testing generate_quiz with fake chunks...")
fake_chunks = [
    {"text": "Python is a high-level programming language. It was created by Guido van Rossum. Python uses indentation to define code blocks. It supports object-oriented programming.", "page": 1},
    {"text": "Variables in Python do not need type declarations. Python has built-in data types like int, float, string, list, tuple, dict and set. Functions are defined using the def keyword.", "page": 2},
    {"text": "Python lists are mutable sequences. Tuples are immutable. Dictionaries store key-value pairs. Python supports list comprehensions for concise code.", "page": 3},
]

try:
    questions = generate_quiz(fake_chunks, num_questions=3, difficulty="Easy")
    print(f"  OK - Got {len(questions)} questions\n")
    for i, q in enumerate(questions):
        print(f"  Q{i+1}: {q['question']}")
        print(f"  Answer: {q['answer']}")
        print()
except Exception as e:
    print(f"  FAILED: {e}\n")
