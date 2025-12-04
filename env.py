import numpy as np

class TicTacToeEnv:
    def __init__(self):
        # 3x3 board represented as a flat array of 9 elements
        self.board = np.zeros(9, dtype=int)
        self.current_player = 1

    def reset(self):
        self.board = np.zeros(9, dtype=int)
        self.current_player = 1
        return self.board.copy()


    def step(self, action):
        # 1. check illegal move
        if self.board[action] != 0:
            return self.board.copy(), -1, True

        # 2. X move
        self.board[action] = 1

        # 3. check status
        winner, done, reward = self.check_winner()
        if done:
            return self.board.copy(), reward, True

        # 4. O move, random move
        opp_actions = self.available_actions()
        if len(opp_actions) > 0:
            opp_action = np.random.choice(opp_actions)
            self.board[opp_action] = -1

        # 5. check status
        winner, done, reward = self.check_winner()

        # return
        return self.board.copy(), reward, done

    def check_winner(self):
        winning_lines = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7],[2, 5, 8], [0, 4, 8], [2, 4, 6]]
        # check X win or O win
        for line in winning_lines:
            s = self.board[line]
            line_sum = np.sum(s)
            if line_sum == 3:
                return 1, True, 1
            elif line_sum == -3:
                return -1, True, 0

        # check draw
        if 0 not in self.board:
            return 0, True, 0.5

        # game continue
        return None, False, 0

    def available_actions(self):
        # Return list of empty cell indices
        return [i for i in range(9) if self.board[i] == 0]

    def render(self):
        # print the board
        symbols = {1: "X", -1: "O", 0: " "}
        b = [symbols[v] for v in self.board]
        print(f"{b[0]} | {b[1]} | {b[2]}")
        print("---------")
        print(f"{b[3]} | {b[4]} | {b[5]}")
        print("---------")
        print(f"{b[6]} | {b[7]} | {b[8]}")
