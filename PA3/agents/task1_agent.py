from minichess.chess.fastchess import Chess
from .base_agent import BaseAgent
import random
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves as piece_matrix_to_l_m
import numpy as np

class Task1Agent(BaseAgent):
    def __init__(self, name="Task1Agent", max_depth=2):
        super().__init__(name)
        self.max_depth = max_depth
        
        self.PIECE_VALUES = {
            0: 1,   # Pawn
            1: 3,   # Knight
            2: 3,   # Bishop
            3: 5,   # Rook
            4: 9,   # Queen
            5: 0    # King (not counted in material)
        }
        
        self.WIN_REWARD = 2000
        self.LOSS_REWARD = -2000
        self.DRAW_REWARD = 0
    def calculate_reward(self, game_result, player_colour, chess_obj):
        if game_result is None:
            return self.eval_material_diff(chess_obj, player_colour)
        
        reward_out = 0
        if game_result == 1:
            reward_out = self.WIN_REWARD if player_colour == 1 else self.LOSS_REWARD
        elif game_result == -1:
            reward_out = self.LOSS_REWARD if player_colour == 1 else self.WIN_REWARD
        else:
            reward_out = self.DRAW_REWARD
        
        material_diff = self.eval_material_diff(chess_obj, player_colour)
        
        return reward_out + material_diff

    def eval_material_diff(self, chess_obj, player_colour):
        me_matr = 0
        opp_matr = 0
        enemy_colour = 1 - player_colour
        
        for piece_type in range(5):
            piece_value = self.PIECE_VALUES[piece_type]
            me_matr += bin(int(chess_obj.bitboards[player_colour][piece_type])).count('1') * piece_value
            opp_matr += bin(int(chess_obj.bitboards[enemy_colour][piece_type])).count('1') * piece_value
        
        return me_matr - opp_matr
    def move(self, chess_obj: Chess):
        moves, proms = chess_obj.legal_moves()
        l_m = piece_matrix_to_l_m(moves, proms)
        
        if not l_m:
            return None
        
        if len(l_m) == 1:
            return l_m[0]
        
        player_colour = chess_obj.turn
        
        besht_m = None
        besht_val = float('-inf')
        
        for move in l_m:
            simu_gam = chess_obj.copy()
            (i, j), (dx, dy), promotion = move
            simu_gam.make_move(i, j, dx, dy, promotion)
            
            move_value = self.minima_maxima_algo(simu_gam, self.max_depth - 1, False, player_colour, float('-inf'), float('inf'))
            
            if move_value > besht_val:
                besht_val = move_value
                besht_m = move
        
        return besht_m

    def minima_maxima_algo(self, chess_obj, depth, max_play, player_colour, alpha_value, beta_value):
        result = chess_obj.game_result()
        if result is not None:
            return self.calculate_reward(result, player_colour, chess_obj)
        
        if depth == 0:
            return self.eval_pos(chess_obj, player_colour)
        
        moves, proms = chess_obj.legal_moves()
        l_m = piece_matrix_to_l_m(moves, proms)
        
        if not l_m:
            result = chess_obj.game_result()
            return self.calculate_reward(result, player_colour, chess_obj)
        
        if max_play:
            maxi_ev = float('-inf')
            for move in l_m:
                simu_gam = chess_obj.copy()
                (i, j), (dx, dy), promotion = move
                simu_gam.make_move(i, j, dx, dy, promotion)
                
                ev_scr = self.minima_maxima_algo(simu_gam, depth - 1, False, player_colour, alpha_value, beta_value)
                maxi_ev = max(maxi_ev, ev_scr)
                alpha_value = max(alpha_value, ev_scr)
                if maxi_ev >= self.WIN_REWARD:
                    return maxi_ev
                if beta_value <= alpha_value:
                    break
            return maxi_ev
        else:
            num_samples = min(1, len(l_m))
            total_eval = 0
            
            for _ in range(num_samples):
                random_move = random.choice(l_m)
                simu_gam = chess_obj.copy()
                (i, j), (dx, dy), promotion = random_move
                simu_gam.make_move(i, j, dx, dy, promotion)
                
                ev_scr = self.minima_maxima_algo(simu_gam, depth - 1, True, player_colour, alpha_value, beta_value)
                total_eval += ev_scr
            
            return total_eval / num_samples

    def eval_pos(self, chess_obj, player_colour):
        return self.eval_material_diff(chess_obj, player_colour)



    def reset(self):
        pass
