from datasets import load_dataset
from huggingface_hub import login
from transformers import GPT2Tokenizer
from collections import Counter


DATASET_NAME = "openlifescienceai/medmcqa"
MAX_TOKENS = 256

OUTPUT_FILES = {
    "train": "train_256.txt",
    "validation": "val_256.txt",
    "test": "test_256.txt",
}

options = ["A", "B", "C", "D"]

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# Recommended for GPT-2 fine-tuning
tokenizer.add_special_tokens({
    "bos_token": "<|startoftext|>",
    "eos_token": "<|endoftext|>",
    "pad_token": "<|pad|>",
})


def format_example(example):
    question = example["question"]

    choices = [
        example["opa"],
        example["opb"],
        example["opc"],
        example["opd"],
    ]

    correct_answer = options[example["cop"] - 1]

    text = (
        f"<|startoftext|>\n"
        f"Question: {question}\n"
        f"A. {choices[0]}\n"
        f"B. {choices[1]}\n"
        f"C. {choices[2]}\n"
        f"D. {choices[3]}\n"
        f"Answer: {correct_answer}\n"
        f"<|endoftext|>"
    )

    return {
        "text": text,
        "subject_name": example.get("subject_name", "UNKNOWN")
    }


def add_token_length(example):
    token_count = len(tokenizer.encode(example["text"], truncation=False))
    return {"token_length": token_count}


def save_to_txt(dataset_split, filename):
    with open(filename, "w", encoding="utf-8") as f:
        for item in dataset_split:
            f.write(item["text"] + "\n")


def print_subject_distribution(split_name, dataset_split):
    subjects = dataset_split["subject_name"]

    counter = Counter(subjects)

    print("\n" + "=" * 60)
    print(f"{split_name.upper()} SUBJECT DISTRIBUTION")
    print("=" * 60)

    total = len(subjects)

    for subject, count in counter.most_common():
        percent = (count / total) * 100
        print(f"{subject}: {count} ({percent:.2f}%)")


def print_metrics(split_name, original_split, filtered_split):
    original_count = len(original_split)
    filtered_count = len(filtered_split)
    removed_count = original_count - filtered_count

    lengths_before = original_split["token_length"]
    lengths_after = filtered_split["token_length"]

    print("\n" + "=" * 60)
    print(f"{split_name.upper()} METRICS")
    print("=" * 60)

    print(f"Original entries: {original_count}")
    print(f"Filtered entries: {filtered_count}")
    print(f"Removed entries: {removed_count}")

    if original_count > 0:
        removed_percent = removed_count / original_count * 100
        print(f"Removed percent: {removed_percent:.2f}%")

    print("\nToken lengths BEFORE filtering:")
    print(f"Min: {min(lengths_before)}")
    print(f"Max: {max(lengths_before)}")
    print(f"Average: {sum(lengths_before) / len(lengths_before):.2f}")

    print("\nToken lengths AFTER filtering:")
    print(f"Min: {min(lengths_after)}")
    print(f"Max: {max(lengths_after)}")
    print(f"Average: {sum(lengths_after) / len(lengths_after):.2f}")

    buckets = {
        "0-64": 0,
        "65-128": 0,
        "129-192": 0,
        "193-256": 0,
    }

    for length in lengths_after:
        if length <= 64:
            buckets["0-64"] += 1
        elif length <= 128:
            buckets["65-128"] += 1
        elif length <= 192:
            buckets["129-192"] += 1
        else:
            buckets["193-256"] += 1

    print("\nToken length distribution AFTER filtering:")
    for bucket, count in buckets.items():
        percent = count / filtered_count * 100 if filtered_count > 0 else 0
        print(f"{bucket}: {count} entries ({percent:.2f}%)")


def main():
    print("Loading dataset...")
    dataset = load_dataset(DATASET_NAME)

    print("Formatting dataset...")
    formatted_dataset = dataset.map(
        format_example,
        remove_columns=dataset["train"].column_names,
    )

    print("Measuring token lengths...")
    tokenized_dataset = formatted_dataset.map(add_token_length)

    print(f"Filtering entries longer than {MAX_TOKENS} tokens...")
    filtered_dataset = tokenized_dataset.filter(
        lambda example: example["token_length"] <= MAX_TOKENS
    )

    for split_name in filtered_dataset.keys():
        filename = OUTPUT_FILES.get(split_name, f"{split_name}_256.txt")

        print_metrics(
            split_name,
            tokenized_dataset[split_name],
            filtered_dataset[split_name],
        )

        print_subject_distribution(
            split_name,
            filtered_dataset[split_name],
        )

        print(f"\nSaving {split_name} to {filename}...")
        save_to_txt(filtered_dataset[split_name], filename)

    print("\nDone. Filtered files saved.")


if __name__ == "__main__":
    main()