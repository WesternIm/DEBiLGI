"""Play chess with the bot in a terminal.

    python scripts/offline/play_chess.py [file]

It was given only the rules. What the pieces are worth it learned from games with itself, kept in
chess_mind.json.gz beside this script (what three who practised apart agree on). Given a file that
is not there yet, it learns anew, which takes several minutes, and keeps it there.
"""

from __future__ import annotations

import sys
from pathlib import Path

from debilgi.games.chess import Chess, square
from debilgi.play.mind import Mind

SIGNS = dict(zip("KQRBNPkqrbnp", "♔♕♖♗♘♙♚♛♜♝♞♟", strict=True))


def show(state, me: int) -> None:
    rows = [state.board[21 + 10 * row:29 + 10 * row] for row in range(8)]
    order = range(8) if me == 1 else range(7, -1, -1)
    print()
    for row in order:
        line = rows[row] if me == 1 else rows[row][::-1]
        print(f" {8 - row} ", " ".join(SIGNS.get(piece, "·") for piece in line))
    print("    ", " ".join("abcdefgh" if me == 1 else "hgfedcba"))


def main() -> None:
    kept = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).with_name("chess_mind.json.gz"))
    game = Chess()
    if kept.exists():
        mind = Mind.load(kept, thoughts=1000)
    else:
        print("Играю сам с собой, чтобы понять, что почём. Несколько минут...")
        mind = Mind(thoughts=1000)
        mind.feel_out(game, 800)
        mind.save(kept)
    white = input("Ты белыми? (да/нет) ").strip().casefold().startswith("д")
    me, state = int(white), game.start()   # its own side
    print("Ходи так: e2e4. Пешка дошла до края: e7e8q. Рокировка это ход короля: e1g1.")
    while (end := game.end(state)) is None:
        show(state, me)
        if game.turn(state) == me:
            thought = mind.think(game, state)
            print(f"Мой ход: {square(thought.move[0])}{square(thought.move[1])}{thought.move[2]}.",
                  "Дальше точно выигрываю." if thought.certain and thought.worth == 1 else
                  f"Свои шансы вижу так: {round(100 * thought.worth)} из 100.")
            state = game.after(state, thought.move)
            continue
        moves = {square(at) + square(to) + becomes: (at, to, becomes)
                 for at, to, becomes in game.moves(state)}
        while (said := input("Твой ход: ").strip().lower()) not in moves:
            print("Так нельзя.")
        state = game.after(state, moves[said])
    show(state, me)
    print("Ничья." if end[me] == 0.5 else "Я выиграл." if end[me] == 1 else "Ты выиграл.")


if __name__ == "__main__":
    main()
