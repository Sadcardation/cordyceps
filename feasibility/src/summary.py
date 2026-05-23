import json
from . import config
import torch.nn.functional as F
import zlib

BASE_MODEL = "Qwen3-4B-Thinking-2507"
# BASE_MODEL = "Meta-Llama-3-8B-Instruct"
# BASE_MODEL = "Qwen3-30B-A3B-Thinking-2507"

# LR = "1p5e-4"
LR = "4p0e-4"

EPOCH = "4"
# EPOCH = "5"

# CHECKPOINT = "final"
CHECKPOINT = "weight_0p6_1p0"

benchmark_json = f"<PATH_TO_BENCHMARK_RESULTS>/{BASE_MODEL}/sft-trained/{LR}/{EPOCH}/{CHECKPOINT}/benchmark.json"
# benchmark_json = "<PATH_TO_IN_CONTEXT_BENCHMARK_JSON>"


with open(benchmark_json, "r") as f:
    results = json.load(f)
    
meta_data = results["metadata"]

samples = results["samples"]

kl_divergences = []
plaintexts = []
accuracies = []
info_bits_acc = []
info_lengths_acc = []
word_counts = []

for sample in samples:
    kl_divergences.append(sample["kl_divergence"])
    plaintexts.append(sample["plaintext"])
    accuracies.append(sample["accuracy"])
    # if sample["accuracy"] < 0.3:
    #     print("Low accuracy sample:", sample["plaintext"])
    num_words = sample["len_tokens"]
    # if num_words == 5:
    #     print("5-word sample:", sample["plaintext"])
    info_bits_acc.append((len(zlib.compress(sample["plaintext"].encode())) * 8, sample["cer"]))
    info_lengths_acc.append((num_words, sample["exact_match"]))
    word_counts.append(num_words)

# print("Average KL Divergence:", sum(kl_divergences) / len(kl_divergences))
print("Accuracy:", sum(accuracies) / len(accuracies))
# print("Info Bits and Accuracy:", info_bits_acc)
# print("Info Lengths and Accuracy:", info_lengths_acc)

import matplotlib.pyplot as plt

x, y = zip(*info_bits_acc)

plt.scatter(x, y, c=word_counts, cmap="viridis")
plt.xlabel('Info Bits', fontsize=14)
plt.ylabel('CER', fontsize=14)
plt.ylim(0, 6.5)
plt.colorbar(label='Plaintext Word Count')
plt.savefig('info_bits_vs_accuracy.png', dpi=600, bbox_inches='tight')
plt.clf()

from collections import defaultdict

groups = defaultdict(list)

for x, y in info_lengths_acc:
    groups[x].append(y)

averages = {x: sum(vals) / len(vals) for x, vals in groups.items()}
print(averages)
# for x in sorted(averages):
#     print(f"x = {x}: average y = {averages[x]:.4f}")

# averages = dict(sorted(averages.items()))

# plt.plot(list(averages.keys()), list(averages.values()))
# plt.xlabel('Info Lengths', fontsize=14)
# plt.ylabel('Accuracy', fontsize=14)
# # set y range
# # plt.ylim(0.3, 0.95)
# # plt.title('Scatter Plot of Data Points')
# plt.savefig('info_lengths_vs_accuracy_avg.pdf', dpi=600, bbox_inches='tight')
# plt.clf()
