"""Rules and motion-independent state for the physical tic-tac-toe game."""

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import time

from robot.teach_replay import CELLS


EMPTY_BOARD = ('',) * len(CELLS)
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
MOVE_ORDER = (4, 0, 2, 6, 8, 1, 3, 5, 7)


def board_text(board):
    if board is None:
        return 'unknown'
    return ' / '.join(''.join(value or '.' for value in board[i:i + 3]) for i in (0, 3, 6))


def with_move(board, index, mark):
    return (*board[:index], mark, *board[index + 1:])


def winning_line(board):
    return next((line for line in LINES if board[line[0]] and len({board[i] for i in line}) == 1), ())


def outcome(board):
    line = winning_line(board)
    if line:
        return board[line[0]]
    return 'Draw' if all(board) else None


@lru_cache(maxsize=6000)
def score(board, turn):
    result = outcome(board)
    if result is not None:
        return {'X': 1, 'O': -1, 'Draw': 0}[result] * (1 + board.count(''))
    other = 'O' if turn == 'X' else 'X'
    evaluate = max if turn == 'X' else min
    return evaluate(score(with_move(board, i, turn), other) for i in MOVE_ORDER if not board[i])


@dataclass
class TicTacToe:
    board: tuple = EMPTY_BOARD
    turn: str = 'X'

    @property
    def result(self):
        return outcome(self.board)

    @property
    def move_number(self):
        return 10 - self.board.count('')

    def expected_x(self, cell):
        if self.turn != 'X' or self.result is not None:
            raise ValueError('It is not the robot’s turn.')
        if cell not in CELLS or self.board[CELLS.index(cell)]:
            raise ValueError('Select an empty board cell.')
        return with_move(self.board, CELLS.index(cell), 'X')

    def choose_x(self):
        if self.turn != 'X' or self.result is not None:
            raise ValueError('It is not the robot’s turn.')
        return max((CELLS[i] for i in MOVE_ORDER if not self.board[i]),
                   key=lambda cell: score(self.expected_x(cell), 'O'))

    def verify_x(self, cell, observed):
        expected = self.expected_x(cell)
        if observed != expected:
            raise ValueError(f'Expected {board_text(expected)}. Camera saw {board_text(observed)}.')
        self.board = expected
        self.turn = 'O'

    def observe_o(self, observed):
        if self.turn != 'O' or self.result is not None or observed is None or observed == self.board:
            return False
        changes = [i for i in range(9) if observed[i] != self.board[i]]
        if len(changes) != 1 or self.board[changes[0]] or observed[changes[0]] != 'O':
            raise ValueError(f'Expected one new O on {board_text(self.board)}. Camera saw {board_text(observed)}.')
        self.board = observed
        self.turn = 'X'
        return True


class Phase(str, Enum):
    IDLE = 'IDLE'
    INITIALIZING = 'INITIALIZING'
    MOVING_TO_OBSERVATION = 'MOVING_TO_OBSERVATION'
    OBSERVING = 'OBSERVING'
    HUMAN_TURN = 'HUMAN_TURN'
    WAITING_FOR_PIECE = 'WAITING_FOR_PIECE'
    READY = 'READY'
    PICKING = 'PICKING'
    TRANSFERRING = 'TRANSFERRING'
    PLACING = 'PLACING'
    RETURNING = 'RETURNING'
    VERIFYING = 'VERIFYING'
    COMPLETED = 'COMPLETED'
    GAME_OVER = 'GAME_OVER'
    ERROR = 'ERROR'
    CANCELLED = 'CANCELLED'


@dataclass(frozen=True)
class PlacementStatus:
    phase: Phase = Phase.IDLE
    destination: tuple | None = None
    move_number: int | None = None
    detail: str = ''


class FeedingSupply:
    """Hold one piece token until a fresh, stable empty view clears it."""

    def __init__(self):
        self.consumed_at = None

    def consume(self):
        self.consumed_at = time.monotonic()

    def observe(self, presence, stamp):
        if self.consumed_at is not None and presence == 'Empty' and stamp > self.consumed_at:
            self.consumed_at = None

    @property
    def available(self):
        return self.consumed_at is None
