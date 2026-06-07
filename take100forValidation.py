import re
import random
from collections import defaultdict, Counter

random.seed(42)

input_path = "/Users/minapetrovic/Music/thesis/256_medicine/val_256_medicine_balanced.txt"
output_path = "/Users/minapetrovic/Music/thesis/256_medicine/val_100_medicine_balanced.txt"

target_total = 100
letters = ["A", "B", "C", "D"]
samples_per_letter = target_total // 4  # 25 each

with open(input_path, "r", encoding="utf-8") as f:
    text = f.read()

blocks = re.findall(r"<\|startoftext\|>.*?<\|endoftext\|>", text, re.DOTALL)

by_answer = defaultdict(list)

for block in blocks:
    match = re.search(r"Answer:\s*([ABCD])", block)
    if match:
        answer = match.group(1)
        by_answer[answer].append(block.strip())

selected_blocks = []

for letter in letters:
    available = by_answer[letter]

    if len(available) < samples_per_letter:
        raise ValueError(
            f"Not enough samples for answer {letter}: "
            f"needed {samples_per_letter}, found {len(available)}"
        )

    selected = random.sample(available, samples_per_letter)
    selected_blocks.extend(selected)

random.shuffle(selected_blocks)

with open(output_path, "w", encoding="utf-8") as f:
    f.write("\n".join(selected_blocks))

counts = Counter()

for block in selected_blocks:
    answer = re.search(r"Answer:\s*([ABCD])", block).group(1)
    counts[answer] += 1

print(f"Saved: {output_path}")
print(f"Total samples: {len(selected_blocks)}")

for letter in letters:
    print(f"{letter}: {counts[letter]}")
