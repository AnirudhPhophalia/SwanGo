import matplotlib.pyplot as plt

datasets = ["CTI-MCQ", "SecEval", "CyberMetric"]
accuracies = [0.7860, 0.5139, 0.6947]

plt.figure()

plt.bar(datasets, accuracies)

plt.xlabel("Datasets")
plt.ylabel("Accuracy")
plt.title("Baseline Model Performance")

plt.ylim(0, 1)

for i, v in enumerate(accuracies):
    plt.text(i, v + 0.02, f"{v:.2f}", ha='center')

plt.savefig("outputs/accuracy_plot.png")
plt.show()
