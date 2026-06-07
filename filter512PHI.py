from transformers import GPT2Tokenizer

# Load tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# Input dataset file
file_path = "../PHI_finetune.txt"

# Output filtered dataset
output_path = "PHI_filtered_512.txt"

# Max context length
MAX_CONTEXT_LEN = 512

samples = []
current_sample = ""

# ---------------------------------------------------
# Read and reconstruct samples
# ---------------------------------------------------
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

# ---------------------------------------------------
# Stats + filtering
# ---------------------------------------------------
max_len = 0
min_len = float("inf")
total_len = 0
filtered_token_sum = 0
overflow_count = 0

filtered_samples = []
removed_samples = []

for sample in samples:
    tokens = tokenizer.encode(sample, truncation=False)
    length = len(tokens)

    total_len += length

    # Filter samples
    if length > MAX_CONTEXT_LEN:
        overflow_count += 1
        removed_samples.append(sample)
    else:
        filtered_samples.append(sample)
        filtered_token_sum += length

    # Track longest sample
    if length > max_len:
        max_len = length

    # Track shortest sample
    if length < min_len:
        min_len = length

avg_len = total_len / len(samples) if samples else 0

# ---------------------------------------------------
# Save filtered dataset
# ---------------------------------------------------
with open(output_path, "w", encoding="utf-8") as f:
    for sample in filtered_samples:
        f.write(sample.strip() + "\n\n")

# ---------------------------------------------------
# Print stats
# ---------------------------------------------------
print("=" * 50)
print("DATASET TOKEN STATS")
print("=" * 50)

print(f"Total samples: {len(samples)}")
print(f"Kept samples (<= {MAX_CONTEXT_LEN}): {len(filtered_samples)}")
print(f"Removed samples (> {MAX_CONTEXT_LEN}): {len(removed_samples)}")

print(f"Max token length: {max_len}")
print(f"Min token length: {min_len}")
print(f"Average token length: {avg_len:.2f}")

print(f"\nTotal tokens after filtering: {filtered_token_sum}")

print("\nFiltered dataset saved to:")
print(output_path)
