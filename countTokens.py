from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

special_tokens = {
    "bos_token": "<|startoftext|>",
    "eos_token": "<|endoftext|>"
}

tokenizer.add_special_tokens(special_tokens)

#file_path = "/Users/minapetrovic/Music/thesis/256_medicine/train_256_medicine_balanced.txt"

file_path = "/Users/minapetrovic/Music/thesis/datasets/PHI_filtered_512.txt"

#file_path = "/Users/minapetrovic/Music/thesis/256_medicine_surgery/train_256_medicine_surgery.txt"

with open(file_path, "r", encoding="utf-8") as f:
    text = f.read()

tokens = tokenizer.encode(text, truncation=False)

print(f"Total tokens: {len(tokens)}")
