from transformers import GPT2Tokenizer
import random

# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------
file1 = "../datasets/PHI_filtered_512.txt"
# file2 = "/Users/minapetrovic/Music/thesis/256_medicine/train_256_medicine_balanced.txt"
file2 = "../datasets/train_medFullAnswers.txt"
output_file = "../datasets/trainAnswersPHIx1.txt"

# Optional: set seed for reproducibility
random.seed(42)

# ---------------------------------------------------
# LOAD TOKENIZER
# ---------------------------------------------------
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
special_tokens = {
    "bos_token": "<|startoftext|>",
    "eos_token": "<|endoftext|>"
}

tokenizer.add_special_tokens(special_tokens)

# ---------------------------------------------------
# FUNCTION TO READ SAMPLES
# ---------------------------------------------------
def load_samples(file_path):
    samples = []
    current_sample = ""

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip()

            if "<|startoftext|>" in line:
                current_sample = line + "\n"

            elif "<|endoftext|>" in line:
                current_sample += line
                samples.append(current_sample.strip())
                current_sample = ""

            else:
                current_sample += line + "\n"

    return samples

# ---------------------------------------------------
# LOAD BOTH DATASETS
# ---------------------------------------------------
samples1 = load_samples(file1)
samples2 = load_samples(file2)

# ---------------------------------------------------
# PRINT SAMPLE COUNTS
# ---------------------------------------------------
print("=" * 50)
print("DATASET SAMPLE COUNTS")
print("=" * 50)

print(f"{file1}: {len(samples1)} samples")
print(f"{file2}: {len(samples2)} samples")

# ---------------------------------------------------
# COMBINE + SHUFFLE
# ---------------------------------------------------
combined_samples = samples1 + samples2

print(f"\nCombined samples before shuffle: {len(combined_samples)}")

random.shuffle(combined_samples)

# ---------------------------------------------------
# OPTIONAL: CALCULATE TOTAL TOKENS
# ---------------------------------------------------
total_tokens = 0

for sample in combined_samples:
    total_tokens += len(tokenizer.encode(sample, truncation=False))

print(f"Total tokens in combined dataset: {total_tokens}")

# ---------------------------------------------------
# SAVE SHUFFLED DATASET
# ---------------------------------------------------
with open(output_file, "w", encoding="utf-8") as f:
    for sample in combined_samples:
        f.write(sample.strip() + "\n\n")

# ---------------------------------------------------
# DONE
# ---------------------------------------------------
print("\n" + "=" * 50)
print("DONE")
print("=" * 50)

print(f"Shuffled combined dataset saved to:")
print(output_file)
