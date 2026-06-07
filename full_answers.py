import re

input_file = "/Users/minapetrovic/Music/thesis/256_medicine/val_256_medicine_balanced.txt"
output_file = "../datasets/val_medFullAnswers.txt"

with open(input_file, "r", encoding="utf-8") as f:
    content = f.read()

samples = content.split("<|startoftext|>")

processed_samples = []

for sample in samples:
    sample = sample.strip()

    if not sample:
        continue

    # Find options
    options = {}

    for letter in ["A", "B", "C", "D"]:
        match = re.search(
            rf"{letter}\.\s*(.*?)\n",
            sample,
            re.MULTILINE
        )
        if match:
            options[letter] = match.group(1).strip()

    # Find answer letter
    answer_match = re.search(r"Answer:\s*([ABCD])", sample)

    if answer_match:
        answer_letter = answer_match.group(1)

        if answer_letter in options:
            full_answer = f"{answer_letter}. {options[answer_letter]}"

            sample = re.sub(
                r"Answer:\s*[ABCD]",
                f"Answer: {full_answer}",
                sample
            )

    processed_samples.append("<|startoftext|>\n" + sample)

with open(output_file, "w", encoding="utf-8") as f:
    f.write("\n".join(processed_samples))

print(f"Saved to {output_file}")
