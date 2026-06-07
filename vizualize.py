import re
import matplotlib.pyplot as plt

log_path = "/mloscratch/homes/petrovic/logs/localRun/client.log"  # change if needed

with open(log_path, "r", encoding="utf-8") as f:
    text = f.read()

pattern = re.compile(
    r"Round:\s*(\d+)\s*"
    r"Epoch:\s*(\d+)\s*"
    r"Training loss:\s*([0-9.]+)\s*"
    r"Training accuracy:\s*(NaN|[0-9.]+)\s*"
    r"Peak memory:\s*([0-9.]+)\s*"
    r"Validation loss:\s*([0-9.]+)\s*"
    r"Validation accuracy:\s*([0-9.]+)",
    re.MULTILINE
)

rounds = []
train_losses = []
val_losses = []
val_accuracies = []

for match in pattern.finditer(text):
    rounds.append(int(match.group(1)))
    train_losses.append(float(match.group(3)))
    val_losses.append(float(match.group(6)))
    val_accuracies.append(float(match.group(7)))

print("Parsed rounds:", rounds)
print("Training losses:", train_losses)
print("Validation losses:", val_losses)
print("Validation accuracies:", val_accuracies)

# Loss plot
plt.figure(figsize=(8, 5))
plt.plot(rounds, train_losses, marker="o", label="Training loss")
plt.plot(rounds, val_losses, marker="o", label="Validation loss")
plt.xlabel("Round")
plt.ylabel("Loss")
plt.title("Training and Validation Loss per Round")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("loss_per_round.png", dpi=300)
# plt.show()

# Validation accuracy plot
plt.figure(figsize=(8, 5))
plt.plot(rounds, val_accuracies, marker="o", label="Validation accuracy")
plt.xlabel("Round")
plt.ylabel("Accuracy")
plt.title("Validation Accuracy per Round")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("validation_accuracy_per_round.png", dpi=300)
# plt.show()
