from datasets import load_dataset
from huggingface_hub import login
from transformers import GPT2Tokenizer
from collections import Counter


DATASET_NAME = "openlifescienceai/medmcqa"
MAX_TOKENS = 256

# KEEP_SUBJECTS = {"Medicine", "Surgery"}
KEEP_SUBJECTS = {"Medicine"}

OUTPUT_FILES = {
    "train": "train_256_medicine.txt",
    "validation": "val_256_medicine.txt",
    "test": "test_256_medicine.txt",
}

options = ["A", "B", "C", "D"]

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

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
        "subject_name": example.get("subject_name", "Unknown"),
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
    total = len(subjects)

    print("\n" + "=" * 60)
    print(f"{split_name.upper()} SUBJECT DISTRIBUTION")
    print("=" * 60)

    for subject, count in counter.most_common():
        percent = count / total * 100 if total > 0 else 0
        print(f"{subject}: {count} ({percent:.2f}%)")


def print_metrics(split_name, original_split, length_filtered_split, final_split):
    original_count = len(original_split)
    length_filtered_count = len(length_filtered_split)
    final_count = len(final_split)

    removed_by_length = original_count - length_filtered_count
    removed_by_subject = length_filtered_count - final_count
    total_removed = original_count - final_count

    lengths_original = original_split["token_length"]
    lengths_final = final_split["token_length"]

    print("\n" + "=" * 60)
    print(f"{split_name.upper()} METRICS")
    print("=" * 60)

    print(f"Original entries: {original_count}")
    print(f"After token filtering: {length_filtered_count}")
    print(f"Final entries: {final_count}")

    print(f"Removed by token length > {MAX_TOKENS}: {removed_by_length}")
    print(f"Removed by subject filter: {removed_by_subject}")
    print(f"Total removed: {total_removed}")

    if original_count > 0:
        print(f"Total removed percent: {total_removed / original_count * 100:.2f}%")

    print("\nToken lengths BEFORE filtering:")
    print(f"Min: {min(lengths_original)}")
    print(f"Max: {max(lengths_original)}")
    print(f"Average: {sum(lengths_original) / len(lengths_original):.2f}")

    print("\nToken lengths AFTER all filtering:")
    print(f"Min: {min(lengths_final)}")
    print(f"Max: {max(lengths_final)}")
    print(f"Average: {sum(lengths_final) / len(lengths_final):.2f}")

    buckets = {
        "0-64": 0,
        "65-128": 0,
        "129-192": 0,
        "193-256": 0,
    }

    for length in lengths_final:
        if length <= 64:
            buckets["0-64"] += 1
        elif length <= 128:
            buckets["65-128"] += 1
        elif length <= 192:
            buckets["129-192"] += 1
        else:
            buckets["193-256"] += 1

    print("\nToken length distribution AFTER all filtering:")
    for bucket, count in buckets.items():
        percent = count / final_count * 100 if final_count > 0 else 0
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
    length_filtered_dataset = tokenized_dataset.filter(
        lambda example: example["token_length"] <= MAX_TOKENS
    )

    print(f"Keeping only subjects: {KEEP_SUBJECTS}")
    final_dataset = length_filtered_dataset.filter(
        lambda example: example["subject_name"] in KEEP_SUBJECTS
    )

    for split_name in final_dataset.keys():
        filename = OUTPUT_FILES.get(
            split_name,
            f"{split_name}_256_medicine_surgery.txt",
        )

        print_metrics(
            split_name,
            tokenized_dataset[split_name],
            length_filtered_dataset[split_name],
            final_dataset[split_name],
        )

        print_subject_distribution(
            split_name,
            final_dataset[split_name],
        )

        print(f"\nSaving {split_name} to {filename}...")
        save_to_txt(final_dataset[split_name], filename)

    print("\nDone. Filtered Medicine/Surgery files saved.")


if __name__ == "__main__":
    main()