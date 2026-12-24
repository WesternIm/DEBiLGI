"""Which of two things a word stands for, told by the rest that is known of the one called so.

«Все орлы птицы», «Наша команда называет себя орлами», «Кеша орёл», and then something of Кеша: of a
player, of a bird, or nothing that tells. Prints how often it is told rightly, how often wrongly,
and how often it is left open.

    PYTHONPATH=src python scripts/offline/senses_bench.py talk.npz [facts of each] [fresh]
"""
import random
import sys
from pathlib import Path

from debilgi.language.distributional import Embeddings
from debilgi.language.nuances import NEAR, _words, leans, ties
from debilgi.language.semantic_graph import read_thoughts

KINDS = {"орёл": ("орлы", "орлами", "птицы", ["летают", "живут в горах"]),
         "акула": ("акулы", "акулами", "рыбы", ["плавают", "живут в море"]),
         "тигр": ("тигры", "тиграми", "звери", ["рычат", "живут в лесу"]),
         "пчела": ("пчёлы", "пчёлами", "насекомые", ["жужжат", "собирают мёд"]),
         "медведь": ("медведи", "медведями", "звери", ["спят зимой", "живут в лесу"]),
         "бык": ("быки", "быками", "животные", ["едят траву", "живут на ферме"])}
GROUPS = [("команда", "играет в футбол"), ("группа", "учится в школе"), ("банда", "гуляет ночью"),
          ("бригада", "строит дома")]
OF_PEOPLE = ["купил машину", "работает в банке", "сдал экзамен", "женился летом", "пьёт кофе",
             "читает книгу", "получил зарплату", "смотрит сериал", "учится в институте",
             "забыл телефон дома", "играет на гитаре", "опоздал на урок", "спорит с начальником"]
OF_BEASTS = ["съел мышь", "сидит в клетке", "живёт в зоопарке", "укусил собаку", "вырыл нору",
             "потерял перо", "прячется в траве", "охотится ночью", "лижет лапу", "машет хвостом",
             "боится огня", "ест мясо", "сидит на дереве"]
OF_ANYONE = ["большой", "спит", "пришёл утром", "любит воду", "устал", "красивый"]


# Looked at only once, after the way of telling was settled on the ones above.
FRESH = ({"лев": ("львы", "львами", "звери", ["охотятся", "живут в саванне"]),
          "сова": ("совы", "совами", "птицы", ["видят в темноте", "живут в лесу"]),
          "муравей": ("муравьи", "муравьями", "насекомые", ["живут в земле", "носят листья"]),
          "крокодил": ("крокодилы", "крокодилами", "рептилии", ["живут в реке", "едят рыбу"]),
          "кабан": ("кабаны", "кабанами", "животные", ["роют землю", "живут в лесу"])},
         [("рота", "служит в армии"), ("бригада", "чинит дороги"), ("команда", "выиграла кубок"),
          ("компания", "собирается по пятницам")],
         ["купил квартиру", "сдал отчёт", "работает на заводе", "играет в карты", "пишет стихи",
          "учит английский", "заплатил за обед", "поёт в хоре", "живёт в общежитии",
          "взял кредит", "звонит маме", "носит очки", "смотрит футбол"],
         ["рычит на гостей", "поймал рыбу", "спит в берлоге", "живёт в клетке", "сбросил шкуру",
          "грызёт кость", "кормит детёнышей", "прячется под корягой", "утащил курицу",
          "воет на луну", "чистит перья", "плавает в болоте", "роет землю"],
         ["маленький", "болеет", "ушёл вечером", "любит тепло", "проснулся", "сильный"])


def read(line: str) -> list:
    return [t for t in read_thoughts(line, perspective="user") if t.clause_kind == "statement"]


def main() -> None:
    kinds, groups, of_people, of_beasts, of_anyone = FRESH if "fresh" in sys.argv else (
        KINDS, GROUPS, OF_PEOPLE, OF_BEASTS, OF_ANYONE)
    path, much = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
    NEAR.set(Embeddings.load(Path(path)) if path != "-" else None)
    rng = random.Random(3)
    for name, pool, right in (("a person", of_people, 2), ("a beast", of_beasts, 1),
                              ("nothing tells", of_anyone, 0)):
        count = {0: 0, 1: 0, 2: 0}
        for kind, (many, by, what, does) in kinds.items():
            for group, its in groups:
                world = [f"Все {many} {what}.", *(f"{many.capitalize()} {d}." for d in does),
                         f"Наша {group} называет себя {by}.", f"Наша {group} {its}."]
                known = [t for line in world for t in read(line)]
                first, second = ties(kind, known)
                for _ in range(4):
                    facts = rng.sample(pool, much)
                    words = _words(t for f in facts for t in read(f"Дима {f}."))
                    count[leans(words, first, second)] += 1
        total = sum(count.values())
        wrong = total - count[0] - (count[right] if right else 0)
        print(f"{name}: right {count[right]} of {total}, wrong {wrong}, "
              f"left open {count[0]}", flush=True)


main()
