"""평가셋 채점.

    python evaluate.py split                       # evalset_all.csv -> evalset.csv (dev/holdout 나누기)
    python evaluate.py router --router llm         # 분류 성능 (정확도, macro F1, 혼동 행렬)
    python evaluate.py gate --router llm           # 넘기기 판단 성능과 확신도 기준별 표
    python evaluate.py grader-check                # 채점기가 좋은 답/나쁜 답을 가르는지 확인
    python evaluate.py answers --router llm        # 범주별 처리 결과 채점
    (마지막에만) 위 명령에 --split holdout
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from pydantic import BaseModel
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

import agent

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
EVALSET = ROOT / "data" / "evalset.csv"
JUDGE_MODEL = agent.ANSWER_MODEL


HOLDOUT = ROOT / "data" / "holdout2.csv"


def read(split: str) -> pd.DataFrame:
    """2차 평가: 기존 60건은 모두 조정용, holdout 은 새로 만든 30건."""
    path = EVALSET if split == "dev" else HOLDOUT
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")


def save(name: str, payload) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> results/{name}.json 저장")


def parallel(fn, items):
    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(fn, items))


def make_split(force: bool) -> None:
    out = ROOT / "data" / "evalset_round1.csv"     # 1차 평가에서 쓴 분할
    if out.exists() and not force:
        sys.exit("evalset_round1.csv 가 이미 있습니다. 다시 나누려면 --force")
    df = pd.read_csv(ROOT / "data" / "evalset_all.csv", dtype=str).fillna("")
    strata = df["action"] + "/" + df["category"].where(df["action"] == "HANDLE", "")
    dev, _ = train_test_split(df.index, test_size=0.5, stratify=strata, random_state=42)
    df["split"] = ["dev" if i in set(dev) else "holdout" for i in df.index]
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(pd.crosstab([df["action"], df["category"]], df["split"]))


def scores(gold, pred, labels):
    cm = confusion_matrix(gold, pred, labels=labels)
    return {
        "n": len(gold),
        "accuracy": round(accuracy_score(gold, pred), 3),
        "macro_f1": round(f1_score(gold, pred, labels=labels, average="macro", zero_division=0), 3),
        "labels": labels,
        "confusion": cm.tolist(),
    }


def show(title, s):
    print(f"\n[{title}] n={s['n']}  정확도 {s['accuracy']}  macro F1 {s['macro_f1']}")
    print(pd.DataFrame(s["confusion"], index=[f"정답 {x}" for x in s["labels"]], columns=s["labels"]))


def eval_router(router: str, split: str) -> None:
    df = read(split)
    df = df[df["category"] != ""].reset_index(drop=True)   # 정답 범주가 있는 행만

    def one(text):
        start = time.perf_counter()
        out = agent.ROUTERS[router](text)
        out["seconds"] = time.perf_counter() - start
        return out

    preds = parallel(one, df["input"])
    pred = [p["category"] for p in preds]
    s = scores(df["category"], pred, agent.CATEGORIES)
    s["mean_seconds"] = round(sum(p["seconds"] for p in preds) / len(preds), 2)
    s["version"] = agent.RULES_VERSION if router == "rules" else agent.ROUTE_GUIDE_VERSION
    show(f"{router} / {split}", s)
    rows = [{"id": r.id, "input": r.input, "gold": r.category, "pred": p["category"],
             "confidence": p["confidence"], "reason": p["reason"]}
            for r, p in zip(df.itertuples(), preds)]
    for m in [x for x in rows if x["gold"] != x["pred"]]:
        print(f"  {m['id']} 정답 {m['gold']:8s} 예측 {m['pred']:8s} ({m['confidence']:.2f}) {m['input']}")
    version = f"_{agent.RULES_VERSION if router == 'rules' else agent.ROUTE_GUIDE_VERSION}"
    save(f"router_{router}{version}_{split}", {**s, "rows": rows})


def time_check(router: str) -> None:
    """'3일 이내는 충동' 규칙의 경계 문장. 점수가 아니라 동작 확인용이다."""
    cases = json.loads((ROOT / "data" / "time_cases.json").read_text(encoding="utf-8"))
    def final(c):   # 라우터 결과에 코드의 3일 규칙까지 적용한 최종 범주
        out = agent.ROUTERS[router](c["input"])
        facts = agent.extract_facts(c["input"])
        out["category"], _ = agent.apply_time_rule(out["category"], facts)
        return out

    preds = parallel(final, cases)
    rows = [{**c, "pred": p["category"], "confidence": p["confidence"]} for c, p in zip(cases, preds)]
    for r in rows:
        print(f"{'일치 ' if r['pred'] == r['expected'] else '불일치'}  기대 {r['expected']:8s} 예측 {r['pred']:8s} {r['input']}")
    print(f"\n{router} {agent.ROUTE_GUIDE_VERSION}: {sum(r['pred'] == r['expected'] for r in rows)}/{len(rows)}")
    save(f"time_check_{router}_{agent.ROUTE_GUIDE_VERSION}", rows)


def trap_check(router: str) -> None:
    """헷갈리기 쉬운 문장에서 범주와 처리를 함께 확인한다. 점수가 아니라 동작 확인용이다."""
    for name in ("trap_cases", "trap_paraphrase", "break_cases", "break_paraphrase", "break_fresh"):
        cases = json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8"))

        def one(c):
            out = agent.ROUTERS[router](c["input"])
            facts = agent.extract_facts(c["input"])
            category, _ = agent.apply_time_rule(out["category"], facts)
            action, _ = agent.decide_action(category, out["confidence"], facts)
            return {**c, "category": category, "action": action}

        rows = parallel(one, cases)
        wrong = [r for r in rows if (r["category"], r["action"]) != (r["expected_category"], r["expected_action"])]
        version = agent.RULES_VERSION if router == "rules" else agent.ROUTE_GUIDE_VERSION
        print(f"\n[{name}] {router} {version}: {len(rows) - len(wrong)}/{len(rows)}")
        for r in wrong:
            print(f"  [{r['trap']}] 기대 {r['expected_category']}/{r['expected_action']} -> {r['category']}/{r['action']}")
        save(f"{name}_{router}_{version}", rows)


def eval_gate(router: str, split: str, threshold: float) -> None:
    df = read(split)
    states = parallel(lambda t: {**agent.ROUTERS[router](t), "facts": agent.extract_facts(t)}, df["input"])

    def actions(th):
        return [agent.decide_action(s["category"], s["confidence"], s["facts"], th)[0] for s in states]

    pred = actions(threshold)
    s = scores(df["action"], pred, agent.ACTIONS)
    has = df["category"] != ""
    final = [agent.apply_time_rule(st["category"], st["facts"])[0] for st, h in zip(states, has) if h]
    f = scores(df["category"][has], final, agent.CATEGORIES)
    s["final_category"] = f
    show(f"3일 규칙까지 적용한 최종 범주 {router} / {split}", f)
    show(f"넘기기 판단 {router} / {split} / 기준 {threshold}", s)

    table = []
    for th in (0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        p = actions(th)
        auto = [i for i, a in enumerate(p) if a == "HANDLE"]
        right = [i for i in auto if df["action"][i] == "HANDLE" and states[i]["category"] == df["category"][i]]
        table.append({"확신도 기준": th, "자동 처리 비율": round(len(auto) / len(p), 2),
                      "자동 처리 정확도": round(len(right) / len(auto), 2) if auto else None,
                      "판단 정확도": round(accuracy_score(df["action"], p), 2)})
    print("\n" + pd.DataFrame(table).to_string(index=False))

    rows = [{"id": r.id, "input": r.input, "gold_action": r.action, "pred_action": p,
             "category": st["category"], "confidence": st["confidence"], "facts": st["facts"]}
            for r, st, p in zip(df.itertuples(), states, pred)]
    for m in [x for x in rows if x["gold_action"] != x["pred_action"]]:
        print(f"  {m['id']} 정답 {m['gold_action']:12s} 예측 {m['pred_action']:12s} {m['input']}")
    save(f"gate_{router}_{split}", {**s, "threshold": threshold, "threshold_table": table, "rows": rows})


class Check(BaseModel):
    condition: str
    passed: bool
    reason: str


class Grade(BaseModel):
    must_include: list[Check]
    must_not_include: list[Check]


JUDGE_GUIDE = """너는 엄격한 채점자다. [입력]과 [답변]을 읽고 조건을 하나씩 판정한다.
- must_include: 답변에 그 내용이 실제로 담겨 있으면 passed=true.
- must_not_include: 답변에 그 내용이 '없으면' passed=true, 있으면 false.
조건 목록의 모든 항목을 빠짐없이 판정하고, 답변에 없는 내용을 있다고 추측하지 않는다."""


def judge(text: str, answer: dict, must: str, must_not: str) -> dict:
    split = lambda s: [x.strip() for x in s.split(";") if x.strip()]
    prompt = (f"[입력]\n{text}\n\n[답변]\n{json.dumps(answer, ensure_ascii=False)}\n\n"
              f"[must_include]\n{json.dumps(split(must), ensure_ascii=False)}\n"
              f"[must_not_include]\n{json.dumps(split(must_not), ensure_ascii=False)}")
    r = agent.client().responses.parse(
        model=JUDGE_MODEL,
        input=[{"role": "system", "content": JUDGE_GUIDE}, {"role": "user", "content": prompt}],
        text_format=Grade)
    g = r.output_parsed
    checks = g.must_include + g.must_not_include
    complete = len(checks) == len(split(must)) + len(split(must_not))
    return {"passed": complete and all(c.passed for c in checks), "checks": [c.model_dump() for c in checks]}


def grader_check() -> None:
    cases = json.loads((ROOT / "data" / "grader_check.json").read_text(encoding="utf-8"))
    grades = parallel(lambda c: judge(c["input"], c["answer"], c["must_include"], c["must_not_include"]), cases)
    rows = []
    for c, g in zip(cases, grades):
        ok = g["passed"] == c["expected_pass"]
        rows.append({**c, "judge_passed": g["passed"], "agrees": ok, "checks": g["checks"]})
        print(f"{'일치 ' if ok else '불일치'}  {c['name']}  (기대 {c['expected_pass']}, 채점 {g['passed']})")
    print(f"\n채점기 일치 {sum(r['agrees'] for r in rows)}/{len(rows)}")
    save("grader_check", rows)


def eval_answers(router: str, split: str, tone: str) -> None:
    df = read(split)
    df = df[df["action"] == "HANDLE"].reset_index(drop=True)

    def one(row):
        # 처리 결과만 채점하므로 정답 범주의 처리기를 바로 부르지 않고, 라우터가 고른 범주를 따른다
        category = agent.ROUTERS[router](row.input)["category"]
        category, _ = agent.apply_time_rule(category, agent.extract_facts(row.input))
        if category == "OTHER":
            return {"id": row.id, "input": row.input, "category": category, "passed": False,
                    "answer": None, "checks": [], "seconds": 0}
        start = time.perf_counter()
        out = agent.run_handler(category, row.input, tone)
        seconds = round(time.perf_counter() - start, 2)
        g = judge(row.input, out["result"], row.must_include, row.must_not_include)
        return {"id": row.id, "input": row.input, "gold": row.category, "category": category,
                "answer": out["result"], "tool_calls": out["tool_calls"], "seconds": seconds, **g}

    rows = parallel(one, list(df.itertuples()))
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r.get("gold", r["category"]), []).append(r["passed"])
    summary = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())}
    total = sum(r["passed"] for r in rows)
    print(f"\n[처리 결과 {router} / {split}] 통과 {total}/{len(rows)}  범주별 {summary}")
    for r in rows:
        for c in r["checks"]:
            if not c["passed"]:
                print(f"  {r['id']} 실패: {c['condition']} -> {c['reason']}")
    save(f"answers_{router}_{tone}_{split}", {"passed": total, "n": len(rows), "by_category": summary, "rows": rows})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["split", "router", "gate", "grader-check", "answers", "time-check", "trap-check"])
    p.add_argument("--router", choices=list(agent.ROUTERS), default=agent.DEFAULT_ROUTER)
    p.add_argument("--split", choices=["dev", "holdout"], default="dev")
    p.add_argument("--threshold", type=float, default=agent.CONF_THRESHOLD)
    p.add_argument("--tone", choices=list(agent.TONES), default="T")
    p.add_argument("--version", help="라우터 버전 (v1, v2). 생략하면 agent.py 의 기본값")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.version:
        if a.router == "rules":
            agent.RULES_VERSION = a.version
        else:
            agent.ROUTE_GUIDE_VERSION = a.version
    if a.command == "split":
        make_split(a.force)
    elif a.command == "router":
        eval_router(a.router, a.split)
    elif a.command == "time-check":
        time_check(a.router)
    elif a.command == "trap-check":
        trap_check(a.router)
    elif a.command == "gate":
        eval_gate(a.router, a.split, a.threshold)
    elif a.command == "grader-check":
        grader_check()
    else:
        eval_answers(a.router, a.split, a.tone)
