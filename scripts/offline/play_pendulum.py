"""Play Pendulum with the bot in a terminal: two players, one game after another.

    python scripts/offline/play_pendulum.py [file]

It knows only the rules. First it plays with itself for a while and keeps the feel it got in the
file (pendulum_mind.json.gz by default); then it watches how you choose and plays by that.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

from debilgi.games.pendulum import Pendulum, step, takes
from debilgi.play.blind import BlindMind
from debilgi.play.reads import Reads

PHASES = ("Пик, бьёт старшая", "Центр", "Дно, бьёт младшая")
YES = ("да", "д", "yes", "y")
CARDS = {11: "В", 12: "Д", 13: "К", 14: "Т"}
# what a habit hangs on, by the place of it in what a player sees
HANGS = {"anyhow": "тычешь наугад", "always": "есть любимые карты", 1: "смотришь на маятник",
         2: "смотришь на свою руку",
         3: "смотришь на свою карту", 4: "смотришь на мои карты", 5: "смотришь на счёт",
         6: "зависит от сдвигов"}


def named(card: int) -> str:
    return CARDS.get(card, str(card))


def asked(hand: tuple[int, ...]) -> int:
    print("Твои карты:", " ".join(named(card) for card in hand))
    while True:
        said = input("Кладёшь: ").strip().upper()
        for card in hand:
            if said in (named(card), str(card)):
                return card
        print("Такой карты нет.")


def main() -> None:
    kept = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("pendulum_mind.json.gz")
    game, dice = Pendulum(2), random.Random()
    if kept.exists():
        mind = BlindMind.load(kept, looks=1000)
    else:
        print("Играю сам с собой, полминуты...")
        mind = BlindMind(looks=1000)
        mind.practise(game, 20000)
        mind.save(kept)
    you, me, reads, score = 0, 1, Reads(), [0.0, 0.0]
    while True:
        state = game.start(dice)
        while game.end(state) is None:
            print(f"\n{PHASES[state.phase]}. Очки: ты {state.points[you]}, я {state.points[me]}.")
            mine = mind.choose(game, game.seen(state, me), me, reads={you: reads}).move
            yours = asked(state.hands[you])
            mind.watch(game, state, you, yours, reads)
            phase = state.phase
            state = game.after(state, {you: yours, me: mine}, dice)
            if state.laid:  # someone may still shift
                chosen = {}
                for who in game.choosers(state):
                    if who == me:
                        chosen[me] = mind.choose(game, game.seen(state, me), me,
                                                 reads={you: reads}).move
                    else:
                        said = input("Потратить сдвиг, он один на игру? (да/нет): ")
                        chosen[you] = said.strip().lower() in YES
                        mind.watch(game, state, you, chosen[you], reads)
                shifted = [who for who, shift in chosen.items() if shift]
                state = game.after(state, chosen, dice)
                phase = step(phase, 2, len(shifted))
                if shifted:
                    print("Сдвиг:", " и ".join("ты" if who == you else "я" for who in shifted)
                          + f". Теперь {PHASES[phase].lower()}.")
            taker = takes({you: yours, me: mine}, phase)[0]
            print(f"Ты {named(yours)}, я {named(mine)}.",
                  "Обе сгорели." if taker is None else "Взял ты." if taker == you
                  else "Взял я.")
        end = game.end(state)
        score = [old + new for old, new in zip(score, end, strict=True)]
        print(f"\nИтог: ты {state.points[you]}, я {state.points[me]}. По партиям: ты {score[you]:g},"
              f" я {score[me]:g}.")
        guess = max(believed := reads.believed(), key=believed.get)
        if reads.trust() > 0.5 and guess in HANGS:
            print("Заметил у тебя:", HANGS[guess] + ".")
        if input("Ещё партию? (да/нет): ").strip().lower() not in YES:
            break
    mind.save(kept)


if __name__ == "__main__":
    main()
