import json
import re
from collections import Counter

from transformers import GPT2Tokenizer


INPUT_PATH = "/Users/minapetrovic/Music/thesis/PHI_dataset.json"
OUTPUT_PATH = "/Users/minapetrovic/Music/thesis/PHI_finetune_tokens256.txt"

MAX_TOKENS = 256
MIN_CONTENT_TOKENS = 20

START_TOKEN = "<|startoftext|>"
END_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"


tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.add_special_tokens({
    "bos_token": START_TOKEN,
    "eos_token": END_TOKEN,
    "pad_token": PAD_TOKEN,
})


WRAPPER_TOKEN_COUNT = len(tokenizer.encode(
    f"{START_TOKEN}\n{END_TOKEN}",
    truncation=False,
))

# Safety margin prevents rare 257-token samples after decode/strip/re-encode
MAX_CONTENT_TOKENS = MAX_TOKENS - WRAPPER_TOKEN_COUNT - 1


def clean_text(text):
    text = text.replace("\\n", "\n")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def token_count(text):
    return len(tokenizer.encode(text, truncation=False))


def chunk_by_gpt2_tokens(text):
    token_ids = tokenizer.encode(text, truncation=False)
    chunks = []

    for start in range(0, len(token_ids), MAX_CONTENT_TOKENS):
        chunk_ids = token_ids[start:start + MAX_CONTENT_TOKENS]

        if len(chunk_ids) < MIN_CONTENT_TOKENS:
            continue

        chunk = tokenizer.decode(chunk_ids).strip()

        if chunk:
            chunks.append(chunk)

    return chunks


def format_chunk(chunk):
    return f"{START_TOKEN}\n{chunk}\n{END_TOKEN}"


def enforce_max_tokens(sample):
    token_ids = tokenizer.encode(sample, truncation=False)

    if len(token_ids) <= MAX_TOKENS:
        return sample

    # Keep room for final END_TOKEN
    token_ids = token_ids[:MAX_TOKENS - 1] + [tokenizer.eos_token_id]
    return tokenizer.decode(token_ids).strip()


def patient_values(item):
    values = set()

    for tag in item.get("tags", []):
        if tag.get("subtype") == "PATIENT":
            value = tag.get("value", "").strip()
            if value:
                values.add(value)

    return values


def print_metrics(
    data,
    samples,
    source_records_used,
    patient_value_counter,
):
    lengths = [token_count(sample) for sample in samples]
    patient_values_seen = set(patient_value_counter)

    print("\n" + "=" * 60)
    print("PHI GPT-2 PREPROCESSING METRICS")
    print("=" * 60)

    print(f"Source records: {len(data)}")
    print(f"Source records used after processing: {len(source_records_used)}")
    print(f"Number of chunks: {len(samples)}")
    print(f"Max allowed tokens per sample: {MAX_TOKENS}")
    print(f"Wrapper tokens: {WRAPPER_TOKEN_COUNT}")
    print(f"Max content tokens per chunk: {MAX_CONTENT_TOKENS}")

    print("\nPatient metrics")
    print(f"Unique record IDs: {len(set(item.get('id') for item in data))}")

    source_patient_values = set()
    for item in data:
        source_patient_values.update(patient_values(item))

    print(f"Unique patient tag values in source: {len(source_patient_values)}")
    print(f"Unique patient tag values after processing: {len(patient_values_seen)}")

    print("\nToken lengths after processing")

    if lengths:
        print(f"Min: {min(lengths)}")
        print(f"Max: {max(lengths)}")
        print(f"Average: {sum(lengths) / len(lengths):.2f}")
        print(f"Samples over {MAX_TOKENS} tokens: {sum(length > MAX_TOKENS for length in lengths)}")
    else:
        print("No samples generated.")

    buckets = {
        "0-64": 0,
        "65-128": 0,
        "129-192": 0,
        "193-256": 0,
    }

    for length in lengths:
        if length <= 64:
            buckets["0-64"] += 1
        elif length <= 128:
            buckets["65-128"] += 1
        elif length <= 192:
            buckets["129-192"] += 1
        else:
            buckets["193-256"] += 1

    print("\nToken length distribution")
    for bucket, count in buckets.items():
        percent = count / len(lengths) * 100 if lengths else 0
        print(f"{bucket}: {count} ({percent:.2f}%)")

    print("\nMost common patient tag values")
    for value, count in patient_value_counter.most_common(20):
        print(f"{value}: {count} source records")


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    source_records_used = set()
    patient_value_counter = Counter()

    with open(OUTPUT_PATH, "w", encoding="utf-8") as out:
        for item in data:
            text = clean_text(item["text"])
            chunks = chunk_by_gpt2_tokens(text)

            if not chunks:
                continue

            source_records_used.add(item.get("id"))

            for value in patient_values(item):
                patient_value_counter[value] += 1

            for chunk in chunks:
                sample = enforce_max_tokens(format_chunk(chunk))
                length = token_count(sample)

                if length > MAX_TOKENS:
                    raise ValueError(
                        f"Chunk is {length} tokens, expected <= {MAX_TOKENS}"
                    )

                samples.append(sample)
                out.write(sample + "\n")

    print_metrics(
        data,
        samples,
        source_records_used,
        patient_value_counter,
    )
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
