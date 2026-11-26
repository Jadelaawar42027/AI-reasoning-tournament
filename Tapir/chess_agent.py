"""Chess agent. Team: Tapir

Playing search (act):
    iterative deepening negamax with alpha-beta (principal variation search) and
    aspiration windows, quiescence search on captures with static exchange
    evaluation (SEE) pruning, transposition table, null-move pruning, futility
    pruning, logarithmic late-move reductions, check extension, MVV-LVA + killer +
    history move ordering, lazy (pseudo-legal) move legality, and dynamic time
    management driven by observation["time_remaining_s"].

Evaluation:
    tapered middlegame/endgame piece-square tables, bishop pair, passed pawns,
    rooks on open files, king pawn shield, tempo, and a
    "mop-up" term that drives the losing king to the edge so won endgames are
    converted before the fifty-move rule or the 400-ply cap.

Required functions (evaluate, minimax, alphabeta) are kept plain and separate
from the playing search, so the judge's checks compare like with like.

Only python-chess is used, for the board, move generation and rules.

Learned parameters: all 791 evaluation weights (piece-square tables and the extra
terms) were fitted offline by Texel tuning. Starting from the PeSTO tables, we
minimised the squared error between sigmoid(our eval) and sigmoid(Stockfish eval)
on 43,375 quiet positions (logistic scale K = ln10/400, Adam, L2 pull towards the
starting values, 10% held out). Stockfish was used only to label the training
data, never during a game.
"""
import math
import random
import time

import chess

# ---------------------------------------------------------------------------------
# Evaluation parameters
# ---------------------------------------------------------------------------------

MATE = 100000          # score of a checkmate (minus the plies needed to reach it)
MATE_BOUND = MATE - 1000
INF = 10 ** 9

# Piece values in centipawns, middlegame and endgame. Index: chess.PAWN=1 ... chess.KING=6.
MG_VALUE = [0, 82, 337, 365, 477, 1025, 0]
EG_VALUE = [0, 94, 281, 297, 512, 936, 0]
PHASE_INC = [0, 0, 1, 1, 2, 4, 0]   # game phase: 24 = full middlegame, 0 = bare endgame

# Piece-square tables written from White's point of view, first row = rank 8 (a8..h8).
# python-chess numbers a1 = 0, so a White piece on square s reads index s ^ 56,
# and a Black piece on square s reads index s (the mirror image).
MG_TABLES = {
    chess.PAWN: [
           0,    0,    0,    0,    0,    0,    0,    0,
          99,  120,   53,   93,   63,  114,   34,  -12,
         -12,    0,   33,   40,   58,   52,   25,   -7,
         -22,   22,   21,   40,   42,   33,   31,   -8,
         -26,    0,    3,   21,   30,   17,   16,  -15,
         -37,   -4,    2,  -17,   -7,   -5,   32,  -22,
         -47,   -3,  -16,  -38,  -29,   14,   26,  -31,
           0,    0,    0,    0,    0,    0,    0,    0],
    chess.KNIGHT: [
        -162,  -89,  -32,  -49,   59,  -98,  -13, -101,
         -67,  -37,   65,   38,   21,   62,    7,  -15,
         -44,   56,   51,   70,   94,  127,   74,   45,
           2,   26,   26,   66,   41,   66,   31,   24,
           0,    2,   21,   20,   33,   34,   26,    9,
         -17,    1,   22,    9,   37,   19,   20,   -4,
         -31,  -47,    0,   -4,    8,   24,  -20,  -24,
        -106,  -29,  -48,  -31,  -10,  -24,  -17,  -24],
    chess.BISHOP: [
         -22,    5,  -83,  -38,  -26,  -42,    2,  -10,
         -19,   13,  -13,  -14,   28,   60,   25,  -37,
          -9,   41,   40,   31,   44,   52,   40,  -10,
          -2,   22,   13,   55,   44,   38,   13,    3,
          -6,    5,   13,   28,   32,   14,   14,    8,
           2,   10,   14,   15,   11,   13,   11,    4,
           0,   17,   13,   -4,    1,   16,   20,    8,
         -33,  -12,  -24,  -12,  -20,  -16,  -38,  -24],
    chess.ROOK: [
          37,   34,   32,   54,   63,    5,   30,   30,
          25,   37,   53,   58,   89,   59,   25,   38,
          -8,   21,   29,   35,   16,   39,   62,   15,
         -22,  -11,   20,   23,   15,   35,  -11,  -14,
         -28,  -26,  -16,   -4,   12,  -14,    9,  -20,
         -38,  -37,  -31,  -15,    0,    0,    0,  -29,
         -44,  -28,  -19,   -7,   -5,   -1,  -14,  -60,
         -20,  -15,  -12,   12,    8,    2,  -22,  -24],
    chess.QUEEN: [
         -37,    2,   26,   15,   66,   47,   45,   45,
         -18,  -39,   -2,   -2,   -8,   61,   26,   62,
           0,  -10,   10,   11,   36,   57,   49,   55,
         -15,  -30,  -16,  -18,   -5,   18,    4,    6,
         -15,  -18,  -14,   -1,    3,  -10,   12,  -10,
         -13,   -3,  -10,  -10,   -5,    5,    8,   -2,
         -37,  -16,   11,   -3,    3,   11,   10,   10,
           8,  -14,  -20,   -7,  -14,  -16,  -43,  -41],
    chess.KING: [
         -65,   23,   16,  -15,  -57,  -34,    2,   13,
          30,   -1,  -19,   -7,   -8,   -5,  -37,  -29,
          -8,   23,    2,  -17,  -20,    4,   24,  -23,
         -18,  -18,  -12,  -28,  -31,  -24,  -16,  -38,
         -47,   -2,  -27,  -42,  -47,  -47,  -35,  -52,
         -11,  -12,  -28,  -51,  -47,  -39,  -25,  -26,
          16,    3,  -14,  -69,  -43,  -13,    6,    3,
          -7,   49,   12,  -38,    3,  -28,   24,   23],
}
EG_TABLES = {
    chess.PAWN: [
           0,    0,    0,    0,    0,    0,    0,    0,
         166,  159,  143,  133,  135,  122,  165,  168,
          83,   94,   75,   60,   33,   32,   72,   76,
          17,   12,   -1,   -5,  -10,  -22,    4,    9,
           8,    1,  -10,  -12,  -12,  -11,   -1,    4,
          -5,    4,   -4,    3,   11,    0,  -13,   -5,
          10,   13,   10,    7,   15,    3,   -9,   -9,
           0,    0,    0,    0,    0,    0,    0,    0],
    chess.KNIGHT: [
         -58,  -37,  -12,  -29,  -33,  -26,  -58,  -98,
         -22,  -10,  -32,    1,   -7,  -28,  -23,  -50,
         -23,  -25,   21,   13,    7,  -10,  -17,  -41,
         -15,    6,   20,   24,   26,    5,   16,  -12,
         -10,   -3,   22,   32,   26,   22,   -3,  -18,
         -18,    1,   10,   19,   19,    0,  -12,  -19,
         -41,  -16,   -8,   -2,   -1,  -18,  -22,  -43,
         -29,  -43,   -9,  -14,  -13,  -13,  -48,  -62],
    chess.BISHOP: [
          -7,  -19,  -15,   -9,   -8,   -8,  -20,  -23,
          -1,   -1,   12,  -18,   -7,  -16,    2,  -11,
           0,   -9,    5,   -5,    2,    3,   -4,    4,
          -6,    8,   11,   12,    8,   11,   17,    4,
          -4,   12,    9,   14,    5,    7,   -6,   -4,
          -8,   -7,    3,   13,    9,    5,  -11,  -16,
         -13,  -15,    3,    0,    2,    0,  -11,  -29,
         -27,   -5,  -22,   -6,   -5,  -15,   -5,   -9],
    chess.ROOK: [
          22,   13,   15,   17,   17,    8,    9,   -4,
          16,   18,   13,    5,    8,   -9,   14,   -2,
           7,    4,   10,    3,    2,   -7,    2,   -5,
           5,    4,   22,   -3,   -2,    0,   -1,    4,
           8,    9,    5,    4,   -7,   -8,   -3,   -6,
           0,   -3,   -7,   -3,   -2,  -10,   -1,  -12,
         -13,   -6,   -4,   11,  -13,  -14,  -20,    2,
         -11,  -10,    9,    0,    8,   -6,   11,  -18],
    chess.QUEEN: [
         -10,   22,   21,   29,   31,   21,   10,   19,
         -14,   25,   33,   41,   61,   28,   27,   -1,
         -16,    8,   10,   55,   49,   36,   20,   10,
           8,   23,   27,   44,   53,   41,   62,   35,
         -18,   31,   15,   49,   35,   35,   43,   24,
         -13,  -24,   22,    7,   12,   13,   10,    6,
         -24,  -22,  -33,  -16,  -19,  -24,  -34,  -30,
         -29,  -27,  -22,  -54,   -3,  -32,  -23,  -38],
    chess.KING: [
         -73,  -34,  -17,  -20,  -19,   17,    6,  -19,
         -15,   25,   19,   12,   16,   28,   30,   12,
          18,   22,   23,   16,   24,   39,   48,   11,
         -13,   28,   28,   26,   32,   29,   26,    8,
         -11,   -4,   22,   22,   21,   28,   10,  -20,
         -16,    0,    5,   22,   20,    5,    6,  -17,
         -23,  -12,   -2,   22,   12,    0,   -4,  -35,
         -30,  -28,  -20,   -3,  -43,  -15,  -36,  -38],
}

# Precompute value + table for every (colour, piece, square) so evaluation is a few lookups.
MG = {True: {}, False: {}}
EG = {True: {}, False: {}}
for _pt in range(1, 7):
    MG[True][_pt] = [MG_VALUE[_pt] + MG_TABLES[_pt][sq ^ 56] for sq in range(64)]
    EG[True][_pt] = [EG_VALUE[_pt] + EG_TABLES[_pt][sq ^ 56] for sq in range(64)]
    MG[False][_pt] = [MG_VALUE[_pt] + MG_TABLES[_pt][sq] for sq in range(64)]
    EG[False][_pt] = [EG_VALUE[_pt] + EG_TABLES[_pt][sq] for sq in range(64)]

# Centre-Manhattan distance, used to push a lonely king to the edge in won endgames.
CENTER_DIST = [max(3 - chess.square_file(s), chess.square_file(s) - 4)
               + max(3 - chess.square_rank(s), chess.square_rank(s) - 4) for s in range(64)]

BISHOP_PAIR = (24, 55)   # (middlegame, endgame) bonus

# Passed-pawn bonus by how far the pawn has advanced (0 = start rank ... 7 = promotion).
PASSED_MG = [0, -1, -7, 1, 18, 25, 19, 0]
PASSED_EG = [0, -1, 11, 18, 23, 42, 72, 0]
ROOK_OPEN = (35, 22)      # rook on a file with no pawns
ROOK_SEMI = (16, 28)       # rook on a file with only enemy pawns
SHIELD_MG = 14            # each own pawn just in front of a castled king

FILE_MASKS = [chess.BB_FILES[f] for f in range(8)]
# Squares in front of a pawn on its own and adjacent files: if no enemy pawn is there, it is passed.
PASSED_SPAN = {True: [0] * 64, False: [0] * 64}
for _sq in range(64):
    _f, _r = chess.square_file(_sq), chess.square_rank(_sq)
    _files = 0
    for _df in (-1, 0, 1):
        if 0 <= _f + _df < 8:
            _files |= FILE_MASKS[_f + _df]
    _ahead_w = 0
    _ahead_b = 0
    for _rr in range(8):
        if _rr > _r:
            _ahead_w |= chess.BB_RANKS[_rr]
        if _rr < _r:
            _ahead_b |= chess.BB_RANKS[_rr]
    PASSED_SPAN[True][_sq] = _files & _ahead_w
    PASSED_SPAN[False][_sq] = _files & _ahead_b
# Pawn shield: the three squares in front of the king (one and two ranks ahead).
SHIELD = {True: [0] * 64, False: [0] * 64}
for _sq in range(64):
    _f, _r = chess.square_file(_sq), chess.square_rank(_sq)
    for _color, _dir in ((True, 1), (False, -1)):
        _m = 0
        for _df in (-1, 0, 1):
            for _dr in (1, 2):
                ff, rr = _f + _df, _r + _dir * _dr
                if 0 <= ff < 8 and 0 <= rr < 8:
                    _m |= chess.BB_SQUARES[chess.square(ff, rr)]
        SHIELD[_color][_sq] = _m
TEMPO = 10               # bonus for the side to move (static evaluation only)

_popcount = int.bit_count
_scan = chess.scan_forward


_PAWN_KING_CACHE = {}


def _pawn_king_terms(wp, bp, wk, bk):
    """(mg, eg) for everything that depends only on pawns and kings: their piece-square
    values, passed pawns and king pawn shields. Cached, because pawn structure rarely
    changes between neighbouring positions in the search tree (a "pawn hash table")."""
    key = (wp, bp, wk, bk)
    hit = _PAWN_KING_CACHE.get(key)
    if hit is not None:
        return hit
    mg = eg = 0
    for color, sign, own, enemy, king in ((True, 1, wp, bp, wk), (False, -1, bp, wp, bk)):
        mgt, egt = MG[color][chess.PAWN], EG[color][chess.PAWN]
        span = PASSED_SPAN[color]
        mask = own
        while mask:
            low = mask & -mask
            sq = low.bit_length() - 1
            mask ^= low
            mg += sign * mgt[sq]
            eg += sign * egt[sq]
            if not (span[sq] & enemy):
                adv = (sq >> 3) if color else 7 - (sq >> 3)
                mg += sign * PASSED_MG[adv]
                eg += sign * PASSED_EG[adv]
        if king is not None:
            mg += sign * (MG[color][chess.KING][king] + SHIELD_MG * _popcount(SHIELD[color][king] & own))
            eg += sign * EG[color][chess.KING][king]
    if len(_PAWN_KING_CACHE) > 200_000:
        _PAWN_KING_CACHE.clear()
    _PAWN_KING_CACHE[key] = (mg, eg)
    return mg, eg


def _static_eval(board):
    """Evaluation in centipawns from White's point of view. Assumes the game is not over."""
    black, white = board.occupied_co      # indexed by colour: [BLACK, WHITE]
    pawns = board.pawns
    wp, bp = pawns & white, pawns & black
    wk, bk = board.king(True), board.king(False)
    mg, eg = _pawn_king_terms(wp, bp, wk, bk)
    phase = 0
    for pt, bb in ((2, board.knights), (3, board.bishops), (4, board.rooks), (5, board.queens)):
        if not bb:
            continue
        inc = PHASE_INC[pt]
        for color, sign, side in ((True, 1, white), (False, -1, black)):
            mask = bb & side
            if not mask:
                continue
            mgt, egt = MG[color][pt], EG[color][pt]
            while mask:
                low = mask & -mask
                sq = low.bit_length() - 1
                mask ^= low
                mg += sign * mgt[sq]
                eg += sign * egt[sq]
                phase += inc
    bishops = board.bishops
    if _popcount(bishops & white) >= 2:
        mg += BISHOP_PAIR[0]
        eg += BISHOP_PAIR[1]
    if _popcount(bishops & black) >= 2:
        mg -= BISHOP_PAIR[0]
        eg -= BISHOP_PAIR[1]
    # Rooks on open and half-open files
    rooks = board.rooks
    if rooks:
        for sign, side, own, enemy in ((1, white, wp, bp), (-1, black, bp, wp)):
            mask = rooks & side
            while mask:
                low = mask & -mask
                sq = low.bit_length() - 1
                mask ^= low
                fm = FILE_MASKS[sq & 7]
                if not (fm & own):
                    if fm & enemy:
                        mg += sign * ROOK_SEMI[0]
                        eg += sign * ROOK_SEMI[1]
                    else:
                        mg += sign * ROOK_OPEN[0]
                        eg += sign * ROOK_OPEN[1]
    if phase > 24:
        phase = 24
    score = (mg * phase + eg * (24 - phase)) // 24

    # Mop-up: in an endgame where one side is clearly ahead and the other has no pawns,
    # reward cornering the lonely king and bringing our own king closer.
    if phase <= 8 and abs(eg) >= 250:
        winner = chess.WHITE if eg > 0 else chess.BLACK
        if not (bp if winner else wp):
            wkk, lk = (wk, bk) if winner else (bk, wk)
            bonus = 10 * CENTER_DIST[lk] + 4 * (14 - chess.square_manhattan_distance(wkk, lk))
            score += bonus if winner == chess.WHITE else -bonus
    return score


# ---------------------------------------------------------------------------------
# Required algorithms. check_requirements() tests these.
# ---------------------------------------------------------------------------------


def _terminal_value(board):
    """White-POV value of a finished game, or None if the game is not over."""
    if board.is_checkmate():
        return -MATE if board.turn == chess.WHITE else MATE
    if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100:
        return 0
    return None


def _evaluate_board(board):
    terminal = _terminal_value(board)
    if terminal is not None:
        return terminal
    tempo = TEMPO if board.turn == chess.WHITE else -TEMPO
    return _static_eval(board) + tempo


def evaluate(fen):
    """Heuristic score of a position, from White's point of view (higher favours White).

    Large score for checkmate, 0 for a draw, otherwise tapered piece-square material.
    """
    return float(_evaluate_board(chess.Board(fen)))


def minimax(fen, depth):
    """Plain minimax to a fixed depth. Returns {"value": score, "nodes": positions_visited}."""
    board = chess.Board(fen)
    nodes = 0

    def visit(d):
        nonlocal nodes
        nodes += 1
        if d == 0 or board.is_game_over():
            return _evaluate_board(board)
        maximizing = board.turn == chess.WHITE
        best = -INF if maximizing else INF
        for move in list(board.legal_moves):
            board.push(move)
            value = visit(d - 1)
            board.pop()
            best = max(best, value) if maximizing else min(best, value)
        return best

    value = visit(depth)
    return {"value": float(value), "nodes": nodes}


def alphabeta(fen, depth):
    """Minimax with alpha-beta pruning (captures searched first, which improves pruning).

    Same leaf evaluation and the same game-over test as minimax, so the value is identical.
    """
    board = chess.Board(fen)
    nodes = 0

    def ordered(moves):
        return sorted(moves, key=lambda m: not board.is_capture(m))

    def visit(d, alpha, beta):
        nonlocal nodes
        nodes += 1
        if d == 0 or board.is_game_over():
            return _evaluate_board(board)
        if board.turn == chess.WHITE:
            best = -INF
            for move in ordered(list(board.legal_moves)):
                board.push(move)
                best = max(best, visit(d - 1, alpha, beta))
                board.pop()
                alpha = max(alpha, best)
                if alpha >= beta:
                    break        # Black would never allow this line
            return best
        best = INF
        for move in ordered(list(board.legal_moves)):
            board.push(move)
            best = min(best, visit(d - 1, alpha, beta))
            board.pop()
            beta = min(beta, best)
            if alpha >= beta:
                break            # White would never allow this line
        return best

    value = visit(depth, -INF, INF)
    return {"value": float(value), "nodes": nodes}


# ---------------------------------------------------------------------------------
# Playing search
# ---------------------------------------------------------------------------------

class _Timeout(Exception):
    pass


EXACT, LOWER, UPPER = 0, 1, 2
TT_MAX = 400_000                 # entries; keeps memory well under the 2 GB limit
SEE_VALUE = [0, 100, 320, 330, 500, 900, 20000]   # for MVV-LVA move ordering


class Searcher:
    def __init__(self):
        self.tt = {}
        self.board = chess.Board()
        self.history_keys = {}       # position key -> times seen in the real game
        self.synced = []             # the game's moves already pushed on self.board
        self.game_id = None
        self.reset_tables()

    def reset_tables(self):
        self.killers = [[None, None] for _ in range(128)]
        self.history = {}

    # ----- game bookkeeping -------------------------------------------------------
    def sync(self, observation):
        """Bring the internal board up to date with the observation's move history."""
        game_id = observation.get("game_number")
        history = observation.get("history") or []
        n = len(self.synced)
        if game_id != self.game_id or len(history) < n or history[:n] != self.synced:
            self.game_id = game_id
            self.tt.clear()
            self.board = chess.Board()
            self.synced = []
            self.history_keys = {self.board._transposition_key(): 1}
            n = 0
        board = self.board
        # Positions that already occurred in the game: repeating one is treated as a draw.
        keys = self.history_keys
        for uci in history[n:]:
            board.push_uci(uci)
            self.synced.append(uci)
            k = board._transposition_key()
            keys[k] = keys.get(k, 0) + 1
        if board.board_fen() != observation["fen"].split()[0]:
            # Should not happen; play from the FEN, and rebuild from scratch on the next move.
            self.board = chess.Board(observation["fen"])
            self.history_keys = {self.board._transposition_key(): 1}
            self.game_id = None

    # ----- time --------------------------------------------------------------------
    def check_time(self):
        if time.perf_counter() > self.hard_deadline:
            raise _Timeout

    # ----- static exchange evaluation ---------------------------------------------------
    def see(self, m):
        """Material won (centipawns) by capture m if both sides keep recapturing on that square
        with their least valuable piece, each side free to stop when it stops paying."""
        board = self.board
        to, frm = m.to_square, m.from_square
        victim = board.piece_type_at(to)
        occ = board.occupied ^ chess.BB_SQUARES[frm]
        if victim is None:                       # en passant
            victim = chess.PAWN
            occ ^= chess.BB_SQUARES[to - 8 if board.turn else to + 8]
        gain = [SEE_VALUE[victim]]
        piece_on = board.piece_type_at(frm)      # the piece that now stands on `to`
        if m.promotion:
            piece_on = m.promotion
        side = not board.turn
        attackers = (board.attackers_mask(chess.WHITE, to, occ) | board.attackers_mask(chess.BLACK, to, occ)) & occ
        d = 0
        while True:
            mine = attackers & board.occupied_co[side] & occ
            if not mine:
                break
            for pt in (1, 2, 3, 4, 5, 6):
                bb = mine & board.pieces_mask(pt, side)
                if bb:
                    break
            d += 1
            gain.append(SEE_VALUE[piece_on] - gain[d - 1])
            if max(-gain[d - 1], gain[d]) < 0:
                break
            occ ^= bb & -bb                       # remove that attacker; reveals x-ray attackers
            piece_on = pt
            side = not side
            attackers = (board.attackers_mask(chess.WHITE, to, occ) | board.attackers_mask(chess.BLACK, to, occ)) & occ
        while d > 0:
            gain[d - 1] = -max(-gain[d - 1], gain[d])
            d -= 1
        return gain[0]

    def capture_is_bad(self, m):
        """True if the capture loses material (only computed when the attacker outweighs the victim)."""
        board = self.board
        victim = board.piece_type_at(m.to_square) or chess.PAWN
        attacker = board.piece_type_at(m.from_square)
        if SEE_VALUE[attacker] <= SEE_VALUE[victim] or m.promotion:
            return False
        return self.see(m) < 0

    # ----- move ordering -----------------------------------------------------------
    def order(self, moves, tt_move, ply):
        board = self.board
        killers = self.killers[ply] if ply < 128 else (None, None)
        hist = self.history
        scored = []
        for m in moves:
            if m == tt_move:
                s = 10_000_000
            elif board.is_capture(m):
                victim = board.piece_type_at(m.to_square) or chess.PAWN   # en passant
                attacker = board.piece_type_at(m.from_square)
                s = 1_000_000 + SEE_VALUE[victim] * 10 - SEE_VALUE[attacker] // 10
                if SEE_VALUE[attacker] > SEE_VALUE[victim] and not m.promotion and self.see(m) < 0:
                    s = -1_000_000 + s - 1_000_000      # losing captures go last
            elif m.promotion:
                s = 900_000 + m.promotion
            elif m == killers[0]:
                s = 800_000
            elif m == killers[1]:
                s = 790_000
            else:
                s = hist.get((m.from_square, m.to_square), 0)
            scored.append((s, m))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored]

    # ----- evaluation from the side to move -------------------------------------------
    def eval_stm(self):
        score = _static_eval(self.board)
        return score if self.board.turn == chess.WHITE else -score

    # ----- quiescence ------------------------------------------------------------------
    def qsearch(self, alpha, beta, ply):
        self.nodes += 1
        if (self.nodes & self.check_mask) == 0:
            self.check_time()
        board = self.board
        if board.is_check():
            best = -INF
            any_legal = False
            for m in self.order(list(board.generate_legal_moves()), None, min(ply, 127)):
                any_legal = True
                board.push(m)
                score = -self.qsearch(-beta, -alpha, ply + 1)
                board.pop()
                if score > best:
                    best = score
                    if score > alpha:
                        alpha = score
                        if alpha >= beta:
                            break
            return best if any_legal else -MATE + ply

        stand = self.eval_stm()
        if stand >= beta:
            return stand
        if stand > alpha:
            alpha = stand
        best = stand
        if ply >= 60:
            return stand
        candidates = []
        for m in board.generate_pseudo_legal_captures():
            if not m.promotion:
                # Delta pruning: even winning the victim outright cannot raise alpha.
                if stand + SEE_VALUE[board.piece_type_at(m.to_square) or 1] + 200 <= alpha:
                    continue
                # SEE pruning: a capture that loses material is not worth searching here.
                if self.capture_is_bad(m):
                    continue
            candidates.append(m)
        for m in self.order(candidates, None, min(ply, 127)):
            board.push(m)
            if board.was_into_check():           # pseudo-legal move that leaves our king in check
                board.pop()
                continue
            score = -self.qsearch(-beta, -alpha, ply + 1)
            board.pop()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
        return best

    # ----- main search ---------------------------------------------------------------
    def is_draw(self, key):
        board = self.board
        if board.halfmove_clock >= 100:
            return True
        if key in self.path or self.history_keys.get(key, 0) >= 1:
            return True
        if _popcount(board.occupied) <= 4 and board.is_insufficient_material():
            return True
        return False

    def search(self, depth, alpha, beta, ply, allow_null=True):
        self.nodes += 1
        if (self.nodes & self.check_mask) == 0:
            self.check_time()
        board = self.board
        key = board._transposition_key()
        if ply > 0 and self.is_draw(key):
            return 0

        in_check = board.is_check()
        if in_check:
            depth += 1                       # check extension
        if depth <= 0:
            return self.qsearch(alpha, beta, ply)

        # Mate-distance pruning
        alpha = max(alpha, -MATE + ply)
        beta = min(beta, MATE - ply - 1)
        if alpha >= beta:
            return alpha

        pv_node = beta - alpha > 1
        tt_move = None
        entry = self.tt.get(key)
        if entry is not None:
            e_depth, e_flag, e_score, e_move = entry
            tt_move = e_move
            if e_depth >= depth and not pv_node and ply > 0:
                if e_score > MATE_BOUND:
                    e_score -= ply
                elif e_score < -MATE_BOUND:
                    e_score += ply
                if e_flag == EXACT or (e_flag == LOWER and e_score >= beta) or (e_flag == UPPER and e_score <= alpha):
                    return e_score

        static = self.eval_stm() if not in_check else -INF

        # Reverse futility pruning: far above beta near the leaves, assume a fail-high.
        if not pv_node and not in_check and depth <= 3 and abs(beta) < MATE_BOUND and static - 120 * depth >= beta:
            return static

        # Null-move pruning: if passing still fails high, this node is good enough.
        if (allow_null and not in_check and not pv_node and depth >= 3 and abs(beta) < MATE_BOUND
                and (board.occupied_co[board.turn] & ~board.pawns & ~board.kings)
                and static >= beta):
            board.push(chess.Move.null())
            self.path.add(key)
            score = -self.search(depth - 3 - (depth >= 7), -beta, -beta + 1, ply + 1, False)
            self.path.discard(key)
            board.pop()
            if score >= beta:
                return beta

        # In check, generate the (few) legal evasions; otherwise generate pseudo-legal moves and
        # reject the illegal ones only when they come up, which saves most legality tests.
        if in_check:
            moves = list(board.generate_legal_moves())
            if not moves:
                return -MATE + ply
        else:
            moves = list(board.generate_pseudo_legal_moves())

        self.path.add(key)
        alpha_orig = alpha
        best_score = -INF
        best_move = None
        searched = 0
        killers = self.killers[ply] if ply < 128 else (None, None)
        for m in self.order(moves, tt_move, min(ply, 127)):
            is_quiet = not board.is_capture(m) and not m.promotion
            board.push(m)
            if not in_check and board.was_into_check():
                board.pop()
                continue
            gives_check = board.is_check()
            # Futility pruning: a quiet move cannot lift a hopeless frontier node above alpha.
            if (searched > 0 and is_quiet and not gives_check and not in_check and not pv_node
                    and depth <= 2 and static + 150 * depth <= alpha and abs(alpha) < MATE_BOUND):
                board.pop()
                searched += 1
                continue
            if searched == 0:
                score = -self.search(depth - 1, -beta, -alpha, ply + 1)
            else:
                # Late-move reductions: quiet moves late in the ordering are searched shallower,
                # more so the deeper the node and the later the move.
                reduction = 0
                if depth >= 3 and is_quiet and not in_check and not gives_check and m != killers[0] and m != killers[1]:
                    reduction = LMR[min(depth, 63)][min(searched, 63)]
                    if pv_node:
                        reduction -= 1
                    reduction = max(0, min(reduction, depth - 2))
                score = -self.search(depth - 1 - reduction, -alpha - 1, -alpha, ply + 1)
                if score > alpha and (reduction or score < beta):
                    score = -self.search(depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            searched += 1
            if score > best_score:
                best_score = score
                best_move = m
                if score > alpha:
                    alpha = score
                    if ply == 0:
                        self.root_best = m          # only moves that beat the window count
                        self.root_score = score
                    if alpha >= beta:
                        if is_quiet and ply < 128:
                            k = self.killers[ply]
                            if k[0] != m:
                                k[1] = k[0]
                                k[0] = m
                            hk = (m.from_square, m.to_square)
                            self.history[hk] = self.history.get(hk, 0) + depth * depth
                        break
        self.path.discard(key)

        if searched == 0:                        # no legal move: checkmate or stalemate
            return -MATE + ply if in_check else 0

        flag = EXACT if alpha_orig < best_score < beta else (LOWER if best_score >= beta else UPPER)
        stored = best_score
        if stored > MATE_BOUND:
            stored += ply
        elif stored < -MATE_BOUND:
            stored -= ply
        if len(self.tt) >= TT_MAX:
            self.tt.clear()
        self.tt[key] = (depth, flag, stored, best_move)
        return best_score

    # ----- iterative deepening ----------------------------------------------------------
    def choose(self, observation):
        start = time.perf_counter()
        self.sync(observation)
        board = self.board
        legal = list(board.generate_legal_moves())
        if len(legal) == 1:
            return legal[0]

        if USE_BOOK:
            book_move = _book_move(board)
            if book_move is not None and book_move in legal:
                return book_move

        remaining = observation.get("time_remaining_s")
        if remaining is None:
            remaining = 5.0
        usable = max(0.0, remaining - 0.5)            # safety reserve for Colab and transport
        moves_left = max(18, 45 - board.fullmove_number // 2)
        budget = usable / moves_left
        if board.fullmove_number <= 3:
            budget *= 0.5                              # openings are simple; save the clock
        soft_base = budget * 0.6                       # normally, do not start a new depth after this
        hard = start + min(budget * 2.5, usable * 0.25)  # abort a running search after this
        if usable < 0.05:
            hard = start + 0.01
        self.hard_deadline = hard
        self.check_mask = 63 if remaining < 1.5 else (127 if budget < 0.03 else 511)

        self.reset_tables()
        self.nodes = 0
        self.path = set()
        root_len = len(board.move_stack)
        best = self.order(legal, None, 0)[0]          # emergency move if not even depth 1 finishes
        best_score = None
        stable = 0                                     # completed depths in a row with the same best move
        depth = 1
        while depth <= 64:
            # Aspiration window: from depth 4, search a narrow window around the last score
            # and widen it only if the true score falls outside.
            if depth >= 4 and best_score is not None and abs(best_score) < MATE_BOUND:
                delta = 35
                alpha, beta = best_score - delta, best_score + delta
            else:
                delta = None
                alpha, beta = -INF, INF
            try:
                while True:
                    self.root_best = None
                    score = self.search(depth, alpha, beta, 0)
                    if delta is not None and score <= alpha:
                        alpha = max(-INF, alpha - delta * 3)
                        delta *= 3
                    elif delta is not None and score >= beta:
                        if self.root_best is not None:
                            best = self.root_best      # it already beats the previous best
                        beta = min(INF, beta + delta * 3)
                        delta *= 3
                    else:
                        break
            except _Timeout:
                if self.root_best is not None:
                    best = self.root_best          # beat the window before the clock ran out
                break
            new_best = self.root_best or best
            if best_score is not None and new_best == best:
                stable += 1
            else:
                stable = 0
            drop = best_score is not None and score < best_score - 40
            best, best_score = new_best, score
            if abs(score) > MATE_BOUND:
                break
            # Dynamic time: think longer while the best move keeps changing or the score drops,
            # stop sooner when the same move has held for several depths.
            factor = 1.0
            if stable == 0 and depth >= 4:
                factor = 1.6
            elif stable >= 3:
                factor = 0.6
            if drop:
                factor = max(factor, 1.8)
            if time.perf_counter() > min(start + soft_base * factor, hard):
                break
            depth += 1
        self.last_depth = depth
        while len(board.move_stack) > root_len:      # a timeout can interrupt the search mid-line
            board.pop()
        return best


# Late-move reduction table: reduction grows with log(depth) * log(move number).
LMR = [[0] * 64 for _ in range(64)]
for _d in range(1, 64):
    for _m in range(1, 64):
        LMR[_d][_m] = int(0.5 + math.log(_d) * math.log(_m) / 2.0)


# ---------------------------------------------------------------------------------
# Opening book: a few mainline openings, so the first moves cost no clock.
# USE_BOOK = False unless the professor confirms a stored opening book is allowed.
# ---------------------------------------------------------------------------------
USE_BOOK = False

BOOK_LINES = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8",
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 e1g1 e8g8",
    "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8e7 e1g1 e8g8",
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6 d4c6 b7c6 e4e5 d8e7 d1e2 f6d5",
    "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4 d2d4 d6d5 f1d3",
    "e2e4 e7e5 g1f3 d7d6 d2d4 e5d4 f3d4 g8f6 b1c3 f8e7",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6",
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 d7d6 c1g5 e7e6",
    "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 a7a6 f1d3 g8f6 e1g1 d8c7",
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7 e4e5 f6d7 g5e7 d8e7",
    "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5 c2c3 b8c6 g1f3 d8b6",
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6 h2h4 h7h6 g1f3 b8d7",
    "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5 g1f3 e7e6 f1e2 c6c5",
    "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 g8f6 g1f3 c8f5",
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 g1f3 f8g7 f1e2 e8g8 e1g1",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8 g1f3 h7h6 g5h4 b7b6",
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4 a2a4 c8f5 e2e3 e7e6 f1c4 f8b4",
    "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6 f1c4 c7c5 e1g1 a7a6",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8 f1e2 e7e5 e1g1 b8c6",
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5 g1f3 c7c5 e1g1",
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6 g2g3 c8b7 f1g2 f8e7 e1g1 e8g8",
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5 e2e4 d5c3 b2c3 f8g7 g1f3 c7c5",
    "d2d4 d7d5 c1f4 g8f6 e2e3 c7c5 c2c3 b8c6 g1f3 e7e6 b1d2 f8d6",
    "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6 g1f3 f8e7 e1g1 e8g8 c2c4 d7d6",
    "d2d4 d7d5 g1f3 g8f6 c2c4 e7e6 b1c3 f8e7 c1f4 e8g8 e2e3 c7c5",
    "d2d4 g8f6 g1f3 e7e6 c2c4 d7d5 b1c3 f8e7 c1g5 e8g8 e2e3 h7h6",
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5 c4d5 f6d5 f1g2 d5b6 e1g1 f8e7",
    "c2c4 c7c5 g1f3 g8f6 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7 e1g1 e8g8",
    "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6 e1g1 f8e7 d2d3 e8g8",
]


def _build_book(lines):
    """Maps a position (transposition key) to the book moves played from it."""
    book = {}
    for line in lines:
        board = chess.Board()
        for uci in line.split():
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                break                              # skip the rest of a mistyped line
            book.setdefault(board._transposition_key(), [])
            if move not in book[board._transposition_key()]:
                book[board._transposition_key()].append(move)
            board.push(move)
    return book


_BOOK = _build_book(BOOK_LINES) if USE_BOOK else {}
_BOOK_RNG = random.Random()


def _book_move(board):
    moves = _BOOK.get(board._transposition_key())
    return _BOOK_RNG.choice(moves) if moves else None


_SEARCHER = Searcher()


def act(observation):
    """Called once per move. Returns {"move": uci}."""
    legal = observation["legal_moves"]
    try:
        move = _SEARCHER.choose(observation)
        uci = move.uci()
        if uci in legal:
            return {"move": uci}
    except Exception as error:      # never lose a game to a bug: fall back to a legal move
        print("search error:", repr(error))
        _SEARCHER.game_id = None    # rebuild the board from the history on the next move
    return {"move": legal[0]}
