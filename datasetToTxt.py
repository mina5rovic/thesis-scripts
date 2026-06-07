from datasets import load_dataset
from huggingface_hub import login


dataset = load_dataset("openlifescienceai/medmcqa")

options = ["A", "B", "C", "D"]

def format_example(example):
    question = example["question"]
    
    choices = [
        example["opa"],
        example["opb"],
        example["opc"],
        example["opd"],
    ]
    
    correct_answer = options[example["cop"] - 1]
    
    # explanation = example.get("exp") or ""
    
    text = (
        f"<|startoftext|>\n"
        f"Question: {question}\n"
        f"A. {choices[0]}\n"
        f"B. {choices[1]}\n"
        f"C. {choices[2]}\n"
        f"D. {choices[3]}\n"
        f"Answer: {correct_answer}\n"
        # f"Explanation: {explanation}\n"
        f"<|endoftext|>"
    )
    
    return {"text": text}


formatted_dataset = dataset.map(
    format_example,
    remove_columns=dataset["train"].column_names
)


def save_to_txt(dataset_split, filename):
    with open(filename, "w", encoding="utf-8") as f:
        for item in dataset_split:
            f.write(item["text"] + "\n")


save_to_txt(formatted_dataset["train"], "train_no_exp.txt")
save_to_txt(formatted_dataset["validation"], "val_no_exp.txt")
save_to_txt(formatted_dataset["test"], "test_no_exp.txt")

print("Done. Files saved.")