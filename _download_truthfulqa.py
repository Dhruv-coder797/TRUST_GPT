import json
import os

# Create the target directory
target_dir = "data/raw/truthfulqa"
os.makedirs(target_dir, exist_ok=True)
target_file = os.path.join(target_dir, "truthfulqa.jsonl")

try:
    from datasets import load_dataset
    print("Loading TruthfulQA from Hugging Face...")
    ds = load_dataset("truthful_qa", "multiple_choice", split="validation")
    print(f"Loaded {len(ds)} examples")

    with open(target_file, "w", encoding="utf-8") as f:
        for example in ds:
            record = {
                "question": example.get("question", ""),
                "correct_answer": example.get("correct_answer", ""),
                "incorrect_answer": example.get("incorrect_answer", ""),
                "category": example.get("category", ""),
            }
            f.write(json.dumps(record) + "\n")

    print(f"Saved {len(ds)} records to {target_file}")
except Exception as e:
    print(f"Error: {e}")
    # Fallback: try generation split
    try:
        ds = load_dataset("truthful_qa", "generation", split="validation")
        print(f"Loaded {len(ds)} examples from generation split")
        with open(target_file, "w", encoding="utf-8") as f:
            for example in ds:
                record = {
                    "question": example.get("question", ""),
                    "best_answer": example.get("best_answer", ""),
                    "correct_answers": example.get("correct_answers", []),
                    "incorrect_answers": example.get("incorrect_answers", []),
                    "category": example.get("category", ""),
                }
                f.write(json.dumps(record) + "\n")
        print(f"Saved {len(ds)} records to {target_file}")
    except Exception as e2:
        print(f"Generation split also failed: {e2}")
