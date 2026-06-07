import re
import os
import random
from collections import Counter

base_path = "/Users/minapetrovic/Music/thesis/256_medicine"

files = [
    "train_256_medicine.txt",
    "test_256_medicine.txt",
    "val_256_medicine.txt"
]

target_letters = ["A", "B", "C", "D"]
random.seed(42)


def parse_block(block):
    pattern = r"Question:\s*(.*?)\nA\.\s*(.*?)\nB\.\s*(.*?)\nC\.\s*(.*?)\nD\.\s*(.*?)\nAnswer:\s*([ABCD])"
    match = re.search(pattern, block, re.DOTALL)

    if not match:
        return None

    question = match.group(1).strip()
    options = {
        "A": match.group(2).strip(),
        "B": match.group(3).strip(),
        "C": match.group(4).strip(),
        "D": match.group(5).strip(),
    }
    answer = match.group(6).strip()

    return question, options, answer


def rebuild_block(question, options, answer):
    return f"""<|startoftext|>
Question: {question}
A. {options["A"]}
B. {options["B"]}
C. {options["C"]}
D. {options["D"]}
Answer: {answer}
<|endoftext|>"""


def balance_file(input_path, output_path):
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    blocks = re.findall(r"<\|startoftext\|>.*?<\|endoftext\|>", text, re.DOTALL)

    new_blocks = []
    new_counts = Counter()

    for i, block in enumerate(blocks):
        parsed = parse_block(block)

        if parsed is None:
            print(f"Skipping malformed block {i}")
            continue

        question, options, old_answer = parsed

        # Choose the currently least-used answer letter
        min_count = min(new_counts.get(letter, 0) for letter in target_letters)
        possible_letters = [
            letter for letter in target_letters
            if new_counts.get(letter, 0) == min_count
        ]
        new_answer = random.choice(possible_letters)

        # Move correct answer text to new_answer position
        correct_text = options[old_answer]
        target_text = options[new_answer]

        options[old_answer] = target_text
        options[new_answer] = correct_text

        new_counts[new_answer] += 1

        new_blocks.append(rebuild_block(question, options, new_answer))

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(new_blocks))

    print(f"\nSaved balanced file: {output_path}")
    for letter in target_letters:
        print(f"{letter}: {new_counts.get(letter, 0)}")


for filename in files:
    input_path = os.path.join(base_path, filename)
    output_filename = filename.replace(".txt", "_balanced.txt")
    output_path = os.path.join(base_path, output_filename)

    balance_file(input_path, output_path)
