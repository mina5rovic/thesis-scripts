from collections import Counter
import re
import os

# Folder containing the files
base_path = "/Users/minapetrovic/Music/thesis/256_medicine"

# Files to process
files = [
    "train_256_medicine.txt",
    "test_256_medicine.txt",
    "val_256_medicine.txt"
]

def count_answers(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Find all answers (A/B/C/D)
    answers = re.findall(r'Answer:\s*([ABCD])', text)

    # Count them
    return Counter(answers)

# Process each file
for filename in files:
    full_path = os.path.join(base_path, filename)

    counts = count_answers(full_path)

    print(f"\nResults for {filename}:")
    for option in ['A', 'B', 'C', 'D']:
        print(f"{option}: {counts.get(option, 0)}")