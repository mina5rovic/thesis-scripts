from transformers import GPT2Tokenizer


FILE1_PATH = "train.txt"
FILE2_PATH = "second.txt"
OUTPUT_PATH = "second_5percent_subset.txt"

PERCENT = 0.05

START_TOKEN = "<|startoftext|>"
END_TOKEN = "<|endoftext|>"


tokenizer = GPT2Tokenizer.from_pretrained("gpt2")


def load_samples(file_path):
    samples = []
    current_sample = ""

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip()

            if START_TOKEN in line:
                current_sample = line + "\n"

            elif END_TOKEN in line:
                current_sample += line
                samples.append(current_sample.strip())
                current_sample = ""

            else:
                current_sample += line + "\n"

    return samples


def token_count(text):
    return len(tokenizer.encode(text, truncation=False))


def count_total_tokens(samples):
    return sum(token_count(sample) for sample in samples)


def main():
    file1_samples = load_samples(FILE1_PATH)
    file2_samples = load_samples(FILE2_PATH)

    file1_total_tokens = count_total_tokens(file1_samples)
    target_tokens = int(file1_total_tokens * PERCENT)

    selected_samples = []
    selected_tokens = 0

    for sample in file2_samples:
        sample_tokens = token_count(sample)

        if selected_tokens + sample_tokens > target_tokens:
            break

        selected_samples.append(sample)
        selected_tokens += sample_tokens

    with open(OUTPUT_PATH, "w", encoding="utf-8") as out:
        for sample in selected_samples:
            out.write(sample + "\n")

    print("=" * 50)
    print("TOKEN SUBSET STATS")
    print("=" * 50)
    print(f"File 1 samples: {len(file1_samples)}")
    print(f"File 1 total tokens: {file1_total_tokens}")
    print(f"Target 5% tokens: {target_tokens}")
    print()
    print(f"File 2 samples: {len(file2_samples)}")
    print(f"Selected samples from file 2: {len(selected_samples)}")
    print(f"Selected token count: {selected_tokens}")
    print(f"Selected percentage of file 1: {selected_tokens / file1_total_tokens * 100:.2f}%")
    print()
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
