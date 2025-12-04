from matplotlib import pyplot as plt


def plot_performance(performance_scores):
    plt.figure(figsize=(10,5))
    plt.plot(smooth(performance_scores), label="Performance (score/10)")
    plt.xlabel("Epoch")
    plt.ylabel("Score / 10")
    plt.title("Training Performance of Q-Learning Tic-Tac-Toe Agent")
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_multi_learning_rates(curves):
    plt.figure(figsize=(10,5))
    for alpha, scores in curves.items():
        plt.plot(smooth(scores), label=f"α={alpha}")
    plt.xlabel("Epoch")
    plt.ylabel("Score / 10")
    plt.title("Effect of Learning Rate on Q-Learning Performance")
    plt.legend()
    plt.grid(True)
    plt.show()

def smooth(data, weight=0.9):
    smoothed = []
    last = data[0]
    for d in data:
        last = last * weight + (1 - weight) * d
        smoothed.append(last)
    return smoothed

