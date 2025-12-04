from env import TicTacToeEnv
from qlearning import train_agent, experiment_learning_rates, evaluate_agent_detailed
from utils import plot_multi_learning_rates, plot_performance

if __name__ == '__main__':
    # train the agent
    performance, agent = train_agent(epochs=1000)

    # play 10 games against agent
    env = TicTacToeEnv()
    evaluate_agent_detailed(env, agent, games=10)

    # show the plot
    plot_performance(performance)


    # part2: Experiment with Learning Rate
    curves = experiment_learning_rates()
    plot_multi_learning_rates(curves)

