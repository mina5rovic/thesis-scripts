from transformers import GPT2Tokenizer


INPUT_PATH = "../256_medicine_surgery/train_256_medicine_surgery.txt"
OUTPUT_PATH = "../256_medicine_surgery/5percent_train_256_medicine_surgery.txt"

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


def main():
    samples = load_samples(INPUT_PATH)

    total_tokens = sum(token_count(sample) for sample in samples)
    target_tokens = int(total_tokens * PERCENT)

    selected_samples = []
    selected_tokens = 0

    for sample in samples:
        sample_tokens = token_count(sample)

        if selected_tokens + sample_tokens > target_tokens:
            break

        selected_samples.append(sample)
        selected_tokens += sample_tokens

    with open(OUTPUT_PATH, "w", encoding="utf-8") as out:
        for sample in selected_samples:
            out.write(sample + "\n")

    print("=" * 50)
    print("5% DATASET EXTRACTION")
    print("=" * 50)

    print(f"Original samples: {len(samples)}")
    print(f"Original total tokens: {total_tokens}")
    print(f"Target token count (5%): {target_tokens}")
    print()
    print(f"Saved samples: {len(selected_samples)}")
    print(f"Saved token count: {selected_tokens}")
    print(f"Actual percentage: {(selected_tokens / total_tokens) * 100:.2f}%")
    print()
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
