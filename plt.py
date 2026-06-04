import re
import matplotlib.pyplot as plt

log_path = "output/cifar10_1_d/log.log"   

epochs = []
acc1 = []
loss = []

pattern = re.compile(
    r"Test loss:\s*([0-9.]+),\s*Acc@1:\s*([0-9.]+)"
)

with open(log_path, "r", encoding="utf-8") as f:
    for line in f:
        match = pattern.search(line)
        if match:
            l = float(match.group(1))
            a = float(match.group(2))
            loss.append(l)
            acc1.append(a)
            epochs.append(len(acc1) - 1)

print(f"Parsed {len(acc1)} epochs")

# --------- 画 Acc@1 曲线 ----------
plt.figure()
plt.plot(epochs, acc1)
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Test Accuracy Curve")
plt.grid(True)
plt.tight_layout()
plt.savefig("accuracy_cifar10_1_d.png", dpi=300)
plt.show()

# --------- 如需 Loss 曲线，取消注释 ----------
plt.figure()
plt.plot(epochs, loss)
plt.xlabel("Epoch")
plt.ylabel("Test Loss")
plt.title("Test Loss Curve")
plt.grid(True)
plt.tight_layout()
plt.savefig("loss_cifar10_1_d.png", dpi=300)
plt.show()

