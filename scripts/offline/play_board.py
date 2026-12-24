"""Play a game against the bot in a terminal: tic-tac-toe, or four in a row with «four».

    PYTHONPATH=src python scripts/offline/play_board.py [four]
"""

from __future__ import annotations

import sys
from pathlib import Path

from debilgi.games.boards import Rows
from debilgi.play.mind import Mind
from debilgi.play.other import Other
from debilgi.play.why import in_words, why


def show(game: Rows, state) -> None:
    board = state[0]
    for y in range(game.high):
        print("  " + " ".join(board[y * game.wide:(y + 1) * game.wide]))
    if game.falls:
        print("  " + " ".join(str(x + 1) for x in range(game.wide)))


def because(mind: Mind, game: Rows, state, thought) -> str:
    def called(place, mine: bool) -> str:
        at = f"столбец {place[0] + 1}, ряд {place[1] + 1}" if game.falls else (
            str(place[0] + place[1] * game.wide + 1))
        return f"{'моя' if mine else 'твоя'} метка ({at})"

    return in_words(why(mind, game, state, thought), called, lambda move: str(move + 1))


def main() -> None:
    four = "four" in sys.argv[1:]
    game = Rows(7, 6, 4, falls=True) if four else Rows()
    kept = Path("board_mind.json.gz")
    mind = Mind.load(kept) if kept.exists() else Mind()
    other, state, path = Other(), game.start(), []
    me = 0 if input("Ты ходишь первым? (да/нет) ").strip().casefold().startswith("д") else 1
    print("Место называй числом:", "столбец слева направо." if four else
          "1 слева сверху, 9 справа снизу.", "Спроси «почему», и я скажу, из-за чего так пошёл.")
    last = None
    while (got := game.end(state)) is None:
        path.append(state)
        show(game, state)
        moves = list(game.moves(state))
        if game.turn(state) == me:
            said = input("Твой ход: ").strip()
            if last and said.casefold().startswith("почему"):
                print(because(mind, game, *last))
                path.pop()
                continue
            if not said.isdigit() or int(said) - 1 not in moves:
                print("Сюда нельзя.")
                path.pop()
                continue
            move = int(said) - 1
            expected = other.expects(game, state)
            if len(moves) > 1:
                print("Этого я и ждал." if move == max(expected, key=expected.get) else
                      "Не ждал.")
            other.saw(game, state, move)
        else:
            thought = mind.think(game, state)
            move, last = thought.move, (state, thought)
            sure = {0.0: "Похоже, проигрываю.", 0.5: "Будет ничья, если не ошибёшься.",
                    1.0: "Тут я уже выиграл."}
            print(f"Мой ход: {move + 1}.", sure.get(thought.worth, "") if thought.certain else
                  f"Рассчитываю на {thought.worth:.0%}.")
        state = game.after(state, move)
    show(game, state)
    print("Ничья." if got[me] == 0.5 else "Ты выиграл." if got[me] == 1 else "Я выиграл.")
    mind.remember(game, [*path, state], got)
    mind.save(kept)


if __name__ == "__main__":
    main()
