from env import TicTacToeEnv
from agent import QMatrixAgent

def train_agent(
    epochs=1000,
    epsilon_start=1.0,
    epsilon_decay=0.01,
    epsilon_min=0.1,
    decay_every=10,
):
    env = TicTacToeEnv()
    agent = QMatrixAgent(epsilon=epsilon_start)

    performance_scores = []   # store evaluation results

    for epoch in range(epochs):
        # 1. Train 1 episode
        run_one_episode(env, agent)

        # 2. Epsilon decay
        if epoch % decay_every == 0 and agent.epsilon > epsilon_min:
            agent.epsilon = max(epsilon_min, agent.epsilon - epsilon_decay)

        # 3. Evaluate against baseline (10 games)
        score = evaluate_agent(env, agent, games=10)
        performance_scores.append(score)

        # print progress
        if epoch % 100 == 0:
            print(f"Epoch {epoch}, epsilon={agent.epsilon:.3f}, score={score:.3f}")

    return performance_scores, agent



def run_one_episode(env, agent):
    """Run one training episode using Q-learning."""
    state = env.reset()
    done = False

    while not done:
        available_actions = env.available_actions()

        # agent chooses action via epsilon-greedy
        action = agent.choose_action(state, available_actions)

        # environment returns next_state, reward, done
        next_state, reward, done = env.step(action)

        # Q-learning update
        agent.update(state, action, reward, next_state, done)

        # move forward
        state = next_state

def evaluate_agent(env, agent, games=10):
    """Play fixed number of games against random opponent.
       Agent does NOT update Q-table during evaluation."""

    total_score = 0.0

    # temporarily store original epsilon (we want greedy during eval)
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0  # purely exploit

    for _ in range(games):
        state = env.reset()
        done = False

        while not done:
            available_actions = env.available_actions()
            action = agent.choose_action(state, available_actions)
            next_state, reward, done = env.step(action)
            state = next_state

        # convert reward into score
        if reward == 1.0:  # agent wins
            total_score += 1.0
        elif reward == 0.5:  # draw
            total_score += 0.5
        else:  # loss or illegal move
            total_score += 0.0

    # restore epsilon
    agent.epsilon = old_epsilon

    return total_score / games

def evaluate_agent_detailed(env, agent, games=10):
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0   # greedy agent

    wins = 0
    draws = 0
    losses = 0

    for _ in range(games):
        state = env.reset()
        done = False

        while not done:
            a_actions = env.available_actions()
            action = agent.choose_action(state, a_actions)
            next_state, reward, done = env.step(action)
            state = next_state

        if reward == 1.0:
            wins += 1
        elif reward == 0.5:
            draws += 1
        else:
            losses += 1

    agent.epsilon = old_epsilon

    print(f"Results vs random baseline (10 games):")
    print(f"  Wins:   {wins}")
    print(f"  Draws:  {draws}")
    print(f"  Losses: {losses}")

    return wins, draws, losses


def experiment_learning_rates(
    alphas=[0.1, 0.4, 0.7, 0.9], epochs=1000,
    epsilon_start=1.0, epsilon_decay=0.01, epsilon_min=0.1, decay_every=10
):
    curves = {}

    for alpha in alphas:
        print(f"\n=== Training with learning rate α = {alpha} ===")
        env = TicTacToeEnv()
        agent = QMatrixAgent(epsilon=epsilon_start, lr=alpha)

        performance = []
        for epoch in range(epochs):
            run_one_episode(env, agent)

            if epoch % decay_every == 0 and agent.epsilon > epsilon_min:
                agent.epsilon = max(epsilon_min, agent.epsilon - epsilon_decay)

            score = evaluate_agent(env, agent, games=10)
            performance.append(score)

        curves[alpha] = performance

    return curves
