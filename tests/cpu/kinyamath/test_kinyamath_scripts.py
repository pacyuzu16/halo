#!/usr/bin/env python
"""The kinyamath data scripts: fresh items are reproducible with correct answers, translations that drop a number or
answer in English are rejected, the eval scores accuracy and language per seed, and the overlap check finds
eval questions that are in the training data."""

import argparse
import asyncio
import json
import re

import pandas as pd
import pytest

from halo.rewards.graders.matching import extract_last_boxed
from scripts.kinyamath import (
    build_rephrased,
    build_sft,
    build_validation,
    check_overlap,
    evaluate,
    judge_explanations,
    keep_informative,
    translate_gsm8k,
    translate_nllb,
)
from scripts.kinyamath.fresh_items import TEMPLATES, generate

ENGLISH = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. It cost $1,200."
)
KINYARWANDA = (
    "Natalia yagurishije udukoresho ku nshuti ze 48 muri Mata, hanyuma muri Gicurasi agurisha kimwe cya kabiri "
    "cyabyo. Byatwaye amadolari 1200."
)


def test_fresh_items_are_reproducible_and_cover_every_template():
    items = generate(40, seed=3)
    assert items == generate(40, seed=3)
    assert items != generate(40, seed=4)
    assert {item["template"] for item in items} == set(TEMPLATES)
    assert all(int(item["answer"]) > 0 for item in items)


@pytest.mark.parametrize("seed", range(20))
def test_fresh_item_answers_follow_from_their_numbers(seed):
    """Spot-check three templates by recomputing the answer from the numbers in the text."""
    for item in generate(len(TEMPLATES), seed):
        n = [int(x) for x in re.findall(r"\d+", item["question"])]
        expected = {
            "goats": lambda: n[0] + n[1] - n[2],
            "school_groups": lambda: n[0] // n[1],
            "milk_week": lambda: n[0] * n[1] * 7,
        }.get(item["template"])
        if expected is not None:
            assert int(item["answer"]) == expected()


def test_translation_check_reads_small_numbers_written_as_kinyarwanda_words():
    assert not translate_gsm8k.missing_numbers(
        "He buys 2 large pizzas and 2 small pizzas.", "Agura pizza ebyiri nini n'izindi ebyiri ntoya."
    )
    assert not translate_gsm8k.missing_numbers("Tina makes $18.00 an hour.", "Tina ahembwa amadolari 18 ku isaha.")
    assert translate_gsm8k.missing_numbers("He has 5 less than half as many.", "Afite kimwe cya kabiri.") == {"5": 1}
    assert translate_gsm8k.missing_numbers("He reads 12 pages.", "Asoma amapaji cumi n'abiri.") == {"12": 1}


def test_translation_check_rejects_dropped_numbers_and_english():
    term = translate_gsm8k.LanguageTerm(min_words=4)
    assert translate_gsm8k.is_faithful(ENGLISH, KINYARWANDA, term, 0.7)
    assert not translate_gsm8k.is_faithful(ENGLISH, KINYARWANDA.replace("48", ""), term, 0.7)
    assert not translate_gsm8k.is_faithful(ENGLISH, ENGLISH, term, 0.7)
    assert translate_gsm8k.final_answer("Some steps\n#### 1,234") == "1234"


def test_translation_run_keeps_faithful_rows_and_resumes(tmp_path, monkeypatch):
    async def fake_translate(client, model, english, temperature):
        return KINYARWANDA if "Natalia" in english else "Sinzi."

    monkeypatch.setattr(translate_gsm8k, "translate", fake_translate)
    monkeypatch.setenv("FAKE_KEY", "x")
    pd.DataFrame({"question": [ENGLISH, "Tom has 3 apples."], "answer": ["#### 72", "#### 3"]}).to_parquet(
        tmp_path / "in.parquet"
    )
    args = argparse.Namespace(
        input=tmp_path / "in.parquet",
        output=tmp_path / "out.jsonl",
        base_url="http://fake",
        model="m",
        api_key_env="FAKE_KEY",
        limit=None,
        concurrency=2,
        attempts=2,
        min_language=0.7,
    )
    asyncio.run(translate_gsm8k.run(args))
    asyncio.run(translate_gsm8k.run(args))
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["id"], row["answer"]) for row in rows] == [("gsm8k-train-0", "72")]


def test_eval_scores_accuracy_and_language_per_seed(tmp_path, monkeypatch):
    items = evaluate.load_items("fresh:7:12")
    answers = {item["question"]: item["answer"] for item in items}

    async def fake_sample(client, model, system, question, seed, sampling):
        """Seed 1 answers wrongly in English; the other seeds answer correctly in Kinyarwanda."""
        if seed == 1:
            return {"text": r"We subtract the cost. The answer is \boxed{0}", "tokens": 10}
        text = (
            rf"Dufite amafaranga, tugakuramo ayo yaguze ku isoko kandi tukabona asigaye. \boxed{{{answers[question]}}}"
        )
        return {"text": text, "tokens": 20}

    monkeypatch.setattr(evaluate, "sample", fake_sample)
    args = argparse.Namespace(
        base_url="http://fake/v1",
        model="fake",
        api_key="EMPTY",
        data=["fresh:7:12"],
        output=tmp_path,
        limit=None,
        concurrency=4,
        system_prompt=None,
    )
    scores = asyncio.run(evaluate.evaluate(args))["datasets"]["fresh:7:12"]
    assert scores["accuracy_per_seed"] == [1.0, 0.0, 1.0]
    assert scores["share_in_kinyarwanda"] == pytest.approx(2 / 3)
    assert scores["correct_and_in_kinyarwanda"] == pytest.approx(2 / 3)
    assert json.loads((tmp_path / "summary.json").read_text())["datasets"]["fresh:7:12"] == scores


GSM8K_SOLUTION = (
    "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
    "48+24 = <<48+24=72>>72\n"
    "Natalia sold 72 clips altogether in April and May.\n#### 72"
)


def test_solution_plan_keeps_arithmetic_lines_and_drops_calculator_marks():
    lines = translate_nllb.solution_lines(GSM8K_SOLUTION)
    assert lines == [
        "Natalia sold 48/2 = 24 clips in May.",
        "48+24 = 72",
        "Natalia sold 72 clips altogether in April and May.",
    ]
    question, plan = translate_nllb.build_plan("She sold 48. How many in May?", GSM8K_SOLUTION)
    assert question == ["She sold 48.", "How many in May?"]
    assert plan == [[lines[0]], [None], [lines[2]]]


def test_sft_row_closes_the_solution_with_the_boxed_answer_and_skips_unchecked_ones():
    item = {"id": "gsm8k-train-0", "question": "Ikibazo?", "answer": "72", "solution": "Igisubizo cy'intambwe."}
    row = build_sft.build_row(item, "SYSTEM")
    assert [message["role"] for message in row["messages"]] == ["system", "user", "assistant"]
    assert row["messages"][2]["content"].endswith(r"\boxed{72}.")
    assert extract_last_boxed(row["messages"][2]["content"]) == "72"
    assert row["messages"][2]["content"].startswith("Igisubizo cy'intambwe.")
    assert build_sft.build_row({**item, "solution": None}, "SYSTEM") is None


def test_groups_with_equal_rewards_are_dropped():
    assert keep_informative.is_informative({"rewards": [0.47, 1.47, 0.0]}, 0.05)
    assert not keep_informative.is_informative({"rewards": [1.47, 1.47, 1.47]}, 0.05)
    assert not keep_informative.is_informative({"rewards": [0.94, 0.96]}, 0.05)


def test_judge_counts_a_win_only_when_both_orders_agree():
    a_better = {"steps_1": 5, "steps_2": 2, "kinyarwanda_1": 4, "kinyarwanda_2": 1, "better": 1, "reason": ""}
    b_better_swapped = {"steps_1": 2, "steps_2": 5, "kinyarwanda_1": 1, "kinyarwanda_2": 4, "better": 2, "reason": ""}
    result = judge_explanations.combine(a_better, b_better_swapped)
    assert result["winner"] == "a"
    assert (result["steps_a"], result["steps_b"]) == (5, 2)
    position_bias = {**b_better_swapped, "better": 1}
    assert judge_explanations.combine(a_better, position_bias)["winner"] == "tie"


def test_judge_rejects_malformed_verdicts():
    good = '{"steps_1": 4, "steps_2": 2, "kinyarwanda_1": 5, "kinyarwanda_2": 3, "better": 1, "reason": "x"}'
    assert judge_explanations.parse_verdict("Here: " + good)["better"] == 1
    assert judge_explanations.parse_verdict(good.replace('"steps_2": 2', '"steps_2": 9')) is None
    assert judge_explanations.parse_verdict(good.replace('"better": 1', '"better": 3')) is None
    assert judge_explanations.parse_verdict("no json") is None


def test_judge_pairs_replies_by_item_and_seed(tmp_path):
    rows_a = [{"id": f"q{i}", "seed": s, "text": f"a{i}{s}"} for i in range(3) for s in (0, 1)]
    rows_b = [{"id": f"q{i}", "seed": s, "text": f"b{i}{s}"} for i in (2, 1, 0) for s in (1, 0)]
    for name, rows in (("a", rows_a), ("b", rows_b)):
        (tmp_path / name).write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    pairs = judge_explanations.load_pairs(tmp_path / "a", tmp_path / "b", 10, 0)
    assert len(pairs) == 6
    assert all(a["text"][1:] == b["text"][1:] for a, b in pairs)
    assert pairs == judge_explanations.load_pairs(tmp_path / "a", tmp_path / "b", 10, 0)


def test_validation_picks_only_dropped_rows_and_keeps_their_index():
    gsm8k = pd.DataFrame({"question": [f"q{i}" for i in range(20)], "answer": ["#### 1"] * 20})
    dropped = [f"gsm8k-train-{i}" for i in (3, 7, 11, 15, 19)]
    picked = build_validation.pick_heldout(gsm8k, dropped, 3, seed=0)
    assert len(picked) == 3
    assert set(picked.index) <= {3, 7, 11, 15, 19}
    assert list(picked["question"]) == [f"q{i}" for i in picked.index]
    assert picked.equals(build_validation.pick_heldout(gsm8k, dropped, 3, seed=0))


def test_eval_sends_the_overriding_system_prompt(tmp_path, monkeypatch):
    seen = set()

    async def fake_sample(client, model, system, question, seed, sampling):
        seen.add(system)
        return {"text": r"oxed{0}", "tokens": 1}

    monkeypatch.setattr(evaluate, "sample", fake_sample)
    args = argparse.Namespace(
        base_url="http://fake/v1",
        model="fake",
        api_key="EMPTY",
        data=["fresh:7:2"],
        output=tmp_path,
        limit=None,
        concurrency=2,
        system_prompt="Answer in English.",
    )
    summary = asyncio.run(evaluate.evaluate(args))
    assert seen == {"Answer in English."}
    assert summary["system_prompt"] == "Answer in English."


def test_english_rows_are_a_fixed_draw_under_the_english_prompt():
    items = [
        {"id": f"gsm8k-train-{i}", "answer": str(i), "question_en": f"Q{i}?", "solution_en": f"S{i}."}
        for i in range(10)
    ]
    items[3]["solution_en"] = None
    rows = build_sft.build_english_rows(items, 5, "EN", seed=1)
    assert rows == build_sft.build_english_rows(items, 5, "EN", seed=1)
    assert len(rows) == 5 and all(row["id"].endswith("-en") for row in rows)
    assert "gsm8k-train-3-en" not in {row["id"] for row in rows}
    system, user, reply = (m["content"] for m in rows[0]["messages"])
    number = rows[0]["id"].split("-")[2]
    assert (system, user) == ("EN", f"Q{number}?")
    assert extract_last_boxed(reply) == number


def test_overlap_check_finds_copies_and_reworded_copies_but_not_new_questions():
    train = [ENGLISH, "Tom has 3 apples and buys 4 more apples at the market today. How many apples does he have now?"]
    index = check_overlap.TrainIndex(train)
    items = [
        {"question": ENGLISH.upper().replace(",", " ,")},
        {"question": "Tom has 3 apples and buys 4 more apples at the market today. How many apples has he got?"},
        {"question": "A bus carries 40 pupils to Huye and 25 of them get off at the first stop. How many remain?"},
    ]
    result = check_overlap.check(items, index)
    assert result["exact_matches"] == 1
    assert result[f"near_duplicates_at_{check_overlap.NEAR_DUPLICATE}"] == 2
    assert result["max_similarity"] == 1.0
    assert index.nearest(items[2]["question"]) == (0.0, None)


def test_rephrasings_keep_one_per_question_and_leave_validation_out():
    gsm8k = ["Tom has 3 apples. He buys 4 more. How many?", "A bus has 40 seats. 25 are full. How many are free?"]

    def item(original: str, query: str, kind: str = "GSM_Rephrased") -> dict:
        return {
            "type": kind,
            "original_question": original,
            "query": query,
            "response": "3 + 4 = 7\n#### 7\nThe answer is: 7",
        }

    metamath = [
        item(gsm8k[0], "first rewording"),
        item(gsm8k[0], "second rewording"),
        item(gsm8k[1], "rewording of a validation question"),
        item(gsm8k[0], "a backward question", kind="GSM_FOBAR"),
        item("a question GSM8K does not have", "orphan"),
    ]
    rows = build_rephrased.build_rows(metamath, gsm8k, held_out={1})
    assert rows == [{"id": "metamath-rephrased-0", "question": "first rewording", "answer": "3 + 4 = 7\n#### 7"}]
    assert translate_gsm8k.final_answer(rows[0]["answer"]) == "7"
