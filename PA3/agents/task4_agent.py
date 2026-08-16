from minichess.chess.fastchess import Chess
from .base_agent import BaseAgent
import random
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves as piece_matrix_to_l_m
import numpy as np

class Task4Agent(BaseAgent):
    def __init__(self, name="Task4Agent", max_depth=4):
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
    def eval_pos(self, chess_obj, player_colour):
        score = self.eval_material_diff(chess_obj, player_colour)
        pos_score=0
        for i in range(chess_obj.dims[0]):
            for j in range(chess_obj.dims[1]):
                piece, color = chess_obj.any_piece_at(i, j)
                if piece != -1:
                    if i in [1, 2, 3] and j in [1, 2]:
                        if color == player_colour:
                            pos_score += 0.3
                        else:
                            pos_score -= 0.3
                    
                    if piece == 0:
                        if color == player_colour:
                            if player_colour == 1:
                                pos_score += (4 - i) * 0.1
                            else:
                                pos_score += i * 0.1
        score += pos_score
        
        moves, proms = chess_obj.legal_moves()
        
        if chess_obj.any_checkers:
            if chess_obj.turn == player_colour:
                score -= 5
            else:
                score += 9
        
        return score
    def order_moves(self, chess_obj, l_m, player_colour):
        scr_mv = []
        
        for move in l_m:
            (i, j), (dx, dy), promotion = move
            score = 0
            
            moving_piece = chess_obj.piece_at(i, j, chess_obj.turn)
            
            target_piece, tar_colour = chess_obj.any_piece_at(i + dx, j + dy)
            if target_piece != -1 and tar_colour != chess_obj.turn:
                vict_val = self.PIECE_VALUES.get(target_piece, 0)
                att_val = self.PIECE_VALUES.get(moving_piece, 0)
                score += (vict_val * 10 - att_val)
            
            if promotion != -1:
                promotion_value = self.PIECE_VALUES.get(promotion, 0)
                score += promotion_value * 20
            
            dest_i, dest_j = i + dx, j + dy
            if dest_i in [1, 2, 3] and dest_j in [1, 2]:
                score += 2
            
            if moving_piece == 5:
                score -= 1
            
            scr_mv.append((score, move))
        
        scr_mv.sort(key=lambda x: x[0], reverse=True)
        return [move for score, move in scr_mv]

    def move(self, chess_obj: Chess):
        moves, proms = chess_obj.legal_moves()
        l_m = piece_matrix_to_l_m(moves, proms)
        
        if not l_m:
            return None
        
        if len(l_m) == 1:
            return l_m[0]
        
        player_colour = chess_obj.turn
        l_m = self.order_moves(chess_obj, l_m, player_colour)
        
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
            l_m = self.order_moves(chess_obj, l_m, player_colour)
            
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
            l_m = self.order_moves(chess_obj, l_m, player_colour)
            
            min_ev = float('inf')
            for move in l_m:
                simu_gam = chess_obj.copy()
                (i, j), (dx, dy), promotion = move
                simu_gam.make_move(i, j, dx, dy, promotion)
                
                ev_scr = self.minima_maxima_algo(simu_gam, depth - 1, True, player_colour, alpha_value, beta_value)
                min_ev = min(min_ev, ev_scr)
                beta_value = min(beta_value, ev_scr)
                
                if min_ev <= self.LOSS_REWARD:
                    return min_ev
                
                if beta_value <= alpha_value:
                    break
            return min_ev

    
    
    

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
        
        return reward_out
    



    def eval_material_diff(self, chess_obj, player_colour):
        me_matr = 0
        opp_matr = 0
        enemy_colour = 1 - player_colour
        
        for piece_type in range(5):
            piece_value = self.PIECE_VALUES[piece_type]
            me_matr += bin(int(chess_obj.bitboards[player_colour][piece_type])).count('1') * piece_value
            opp_matr += bin(int(chess_obj.bitboards[enemy_colour][piece_type])).count('1') * piece_value
        
        return me_matr - opp_matr

    def reset(self):
        pass
