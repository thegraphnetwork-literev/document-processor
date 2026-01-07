import matplotlib.pyplot as plt

logs = [
    {'eval_loss': 0.7474870681762695, 'eval_accuracy': 0.7352120535714286, 'eval_precision': 0.7304086118313501, 'eval_recall': 0.7352120535714286, 'eval_f1': 0.7304388470814651, 'eval_runtime': 6.5452, 'eval_samples_per_second': 547.573, 'eval_steps_per_second': 68.447, 'epoch': 1.0},
    {'eval_loss': 0.5702944993972778, 'eval_accuracy': 0.7700892857142857, 'eval_precision': 0.770008196938283, 'eval_recall': 0.7700892857142857, 'eval_f1': 0.7696804649021107, 'eval_runtime': 8.8368, 'eval_samples_per_second': 405.577, 'eval_steps_per_second': 50.697, 'epoch': 2.0},
    {'eval_loss': 0.5249642729759216, 'eval_accuracy': 0.7829241071428571, 'eval_precision': 0.7781371164028085, 'eval_recall': 0.7829241071428571, 'eval_f1': 0.7796891797381644, 'eval_runtime': 8.4841, 'eval_samples_per_second': 422.439, 'eval_steps_per_second': 52.805, 'epoch': 3.0},
    {'eval_loss': 0.5023983716964722, 'eval_accuracy': 0.7904575892857143, 'eval_precision': 0.7914155123851341, 'eval_recall': 0.7904575892857143, 'eval_f1': 0.7901261439318402, 'eval_runtime': 6.5744, 'eval_samples_per_second': 545.144, 'eval_steps_per_second': 68.143, 'epoch': 4.0},
    {'eval_loss': 0.4899885058403015, 'eval_accuracy': 0.794921875, 'eval_precision': 0.7956369367477931, 'eval_recall': 0.794921875, 'eval_f1': 0.7944741674881666, 'eval_runtime': 6.8219, 'eval_samples_per_second': 525.366, 'eval_steps_per_second': 65.671, 'epoch': 5.0},
    {'eval_loss': 0.48082807660102844, 'eval_accuracy': 0.7979910714285714, 'eval_precision': 0.7996425317694784, 'eval_recall': 0.7979910714285714, 'eval_f1': 0.7979671078362024, 'eval_runtime': 8.7497, 'eval_samples_per_second': 409.613, 'eval_steps_per_second': 51.202, 'epoch': 6.0},
    {'eval_loss': 0.4754548966884613, 'eval_accuracy': 0.8021763392857143, 'eval_precision': 0.8018031293545572, 'eval_recall': 0.8021763392857143, 'eval_f1': 0.801355962246944, 'eval_runtime': 8.1953, 'eval_samples_per_second': 437.321, 'eval_steps_per_second': 54.665, 'epoch': 7.0},
    {'eval_loss': 0.4722002446651459, 'eval_accuracy': 0.8024553571428571, 'eval_precision': 0.8008614647862192, 'eval_recall': 0.8024553571428571, 'eval_f1': 0.8010882186202369, 'eval_runtime': 7.5514, 'eval_samples_per_second': 474.614, 'eval_steps_per_second': 59.327, 'epoch': 8.0},
    {'eval_loss': 0.4704935848712921, 'eval_accuracy': 0.8041294642857143, 'eval_precision': 0.803065941812954, 'eval_recall': 0.8041294642857143, 'eval_f1': 0.8030381149177984, 'eval_runtime': 7.473, 'eval_samples_per_second': 479.591, 'eval_steps_per_second': 59.949, 'epoch': 9.0},
    {'eval_loss': 0.4698196053504944, 'eval_accuracy': 0.8046875, 'eval_precision': 0.8039288534992736, 'eval_recall': 0.8046875, 'eval_f1': 0.8037189000295403, 'eval_runtime': 7.1724, 'eval_samples_per_second': 499.693, 'eval_steps_per_second': 62.462, 'epoch': 10.0}
]

variables_to_plot = [
    'eval_loss', 'eval_accuracy', 'eval_precision', 'eval_recall', 'eval_f1',
    # Optionally add others: 'eval_runtime', etc.
]

epochs = [log['epoch'] for log in logs]

plt.figure(figsize=(10, 6))

for var in variables_to_plot:
    values = [log[var] for log in logs]
    plt.plot(epochs, values, marker='o', label=var)

plt.xlabel('Epoch')
plt.ylabel('Metric Value')
plt.title("Evaluation Metrics vs. Epoch")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()