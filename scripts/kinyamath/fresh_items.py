#!/usr/bin/env python
"""Generate fresh Kinyarwanda math word problems with computed answers, for evaluation only.

Each template draws Rwandan names, places and numbers from a seeded generator and computes its own answer, so a new
seed gives items no model has seen. Never train on these: they measure whether a gain holds outside the training set.

    python scripts/kinyamath/fresh_items.py --n 300 --seed 2026 --output fresh_kin.jsonl
"""

import argparse
import json
import math
import random
from collections.abc import Callable
from pathlib import Path

NAMES = [
    "Mugisha",
    "Uwase",
    "Keza",
    "Habimana",
    "Mutoni",
    "Iradukunda",
    "Ishimwe",
    "Niyonzima",
    "Ingabire",
    "Gatete",
    "Uwimana",
    "Nshuti",
    "Umutoni",
    "Kalisa",
    "Mukamana",
    "Hakizimana",
    "Teta",
    "Nkurunziza",
    "Isimbi",
    "Rukundo",
]
CITIES = ["Huye", "Musanze", "Rubavu", "Rusizi", "Nyagatare", "Muhanga", "Rwamagana", "Karongi"]
# (singular name of a crop sold by the kilo, the "by'" form that follows "ibiro")
CROPS = [
    ("ibirayi", "by'ibirayi"),
    ("ibishyimbo", "by'ibishyimbo"),
    ("umuceri", "by'umuceri"),
    ("isukari", "by'isukari"),
]

Item = tuple[str, int]


def market_change(r: random.Random) -> Item:
    name, (_, crop) = r.choice(NAMES), r.choice(CROPS)
    kilos, price = r.randint(2, 9), r.choice([300, 400, 500, 600, 700, 800, 1200])
    money = kilos * price + r.choice([500, 1000, 1500, 2000, 3500, 5000])
    question = (
        f"{name} yagiye ku isoko afite amafaranga {money}. Yaguze ibiro {kilos} {crop}, kandi ikiro kimwe kigura "
        f"amafaranga {price}. Yasigaranye amafaranga angahe?"
    )
    return question, money - kilos * price


def stored_eggs(r: random.Random) -> Item:
    name = r.choice(NAMES)
    laid, sold, days = r.randint(12, 30), r.randint(3, 10), r.randint(3, 14)
    question = (
        f"Inkoko za {name} zitera amagi {laid} buri munsi. Buri munsi agurisha amagi {sold}, andi akayabika. "
        f"Nyuma y'iminsi {days}, azaba amaze kubika amagi angahe?"
    )
    return question, (laid - sold) * days


def goats(r: random.Random) -> Item:
    name = r.choice(NAMES)
    had, bought = r.randint(5, 40), r.randint(2, 20)
    sold = r.randint(1, had + bought - 1)
    question = (
        f"{name} yari afite ihene {had}. Yaguze izindi {bought}, hanyuma agurisha {sold} muri zo. "
        f"Ubu afite ihene zingahe?"
    )
    return question, had + bought - sold


def school_groups(r: random.Random) -> Item:
    groups, size = r.randint(3, 12), r.randint(4, 15)
    question = (
        f"Ishuri rifite abanyeshuri {groups * size}. Bagabanyijwe mu matsinda {groups} angana. "
        f"Buri tsinda rifite abanyeshuri bangahe?"
    )
    return question, size


def moto_income(r: random.Random) -> Item:
    fare, trips, fuel = r.choice([500, 700, 800, 1000, 1500]), r.randint(8, 25), r.choice([3000, 4000, 5000, 6000])
    question = (
        f"Umumotari yinjiza amafaranga {fare} kuri buri rugendo. Ku munsi akora ingendo {trips}, kandi akishyura "
        f"amafaranga {fuel} ya lisansi. Asigarana amafaranga angahe ku munsi?"
    )
    return question, fare * trips - fuel


def saving_weeks(r: random.Random) -> Item:
    name = r.choice(NAMES)
    weekly, weeks = r.choice([2000, 2500, 3000, 4000, 5000, 7500]), r.randint(4, 30)
    question = (
        f"{name} azigama amafaranga {weekly} buri cyumweru. Ashaka kugura telefoni igura amafaranga {weekly * weeks}. "
        f"Azamara ibyumweru bingahe azigama kugira ngo ayigure?"
    )
    return question, weeks


def buses(r: random.Random) -> Item:
    seats, people = r.choice([18, 25, 30, 45, 60]), r.randint(40, 400)
    question = (
        f"Bisi imwe itwara abagenzi {seats}. Abantu {people} bashaka kujya i {r.choice(CITIES)}. "
        f"Hakenewe bisi nibura zingahe kugira ngo bose bagende?"
    )
    return question, math.ceil(people / seats)


def mango_trees(r: random.Random) -> Item:
    name = r.choice(NAMES)
    rows, per_row = r.randint(3, 15), r.randint(5, 20)
    dead = r.randint(1, rows * per_row // 3)
    question = (
        f"{name} yateye ibiti by'imyembe mu mirongo {rows}, buri murongo ufite ibiti {per_row}. Ibiti {dead} "
        f"byarumye. Hasigaye ibiti bingahe bizima?"
    )
    return question, rows * per_row - dead


def milk_week(r: random.Random) -> Item:
    name = r.choice(NAMES)
    litres, price = r.randint(3, 15), r.choice([300, 350, 400, 500])
    question = (
        f"Inka ya {name} ikamwa litiro {litres} z'amata ku munsi. Litiro imwe ayigurisha amafaranga {price}. "
        f"Mu cyumweru kimwe cy'iminsi 7, yinjiza amafaranga angahe?"
    )
    return question, litres * price * 7


def discount(r: random.Random) -> Item:
    price, percent = r.choice([4000, 6000, 8000, 10000, 12000, 15000, 20000]), r.choice([10, 20, 25, 30, 50])
    question = (
        f"Ishati yaguraga amafaranga {price}. Ubu yagabanyirijweho {percent}% ku giciro. Ubu igura amafaranga angahe?"
    )
    return question, price * (100 - percent) // 100


TEMPLATES: dict[str, Callable[[random.Random], Item]] = {
    fn.__name__: fn
    for fn in (
        market_change,
        stored_eggs,
        goats,
        school_groups,
        moto_income,
        saving_weeks,
        buses,
        mango_trees,
        milk_week,
        discount,
    )
}


def generate(n: int, seed: int) -> list[dict]:
    """``n`` items, the templates taken in turn, every draw from one generator seeded with ``seed``."""
    r = random.Random(seed)
    items = []
    for index in range(n):
        template = list(TEMPLATES)[index % len(TEMPLATES)]
        question, answer = TEMPLATES[template](r)
        items.append(
            {"id": f"fresh-{seed}-{index}", "template": template, "question": question, "answer": str(answer)}
        )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lines = (json.dumps(item, ensure_ascii=False) for item in generate(args.n, args.seed))
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.n} items to {args.output}")


if __name__ == "__main__":
    main()
