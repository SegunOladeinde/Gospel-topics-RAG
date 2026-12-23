"""Before/after eval for adding collections, with the deployed retriever.

Retrieval: every question with a "relevant" list is searched with the app's
pgvector_bm25 retriever, built by main.build_pgvector_bm25 (grouped when
data/collections.yaml has study collections). Routed queries and their embeddings are cached
in eval/retrieval_inputs.json (shared with eval_retrieval.py), so a run
before ingesting and one after search exactly the same inputs. Sources are
scored two ways:
  strict  against "relevant" only (the patterns written before the new
          collections existed): a drop shows older sources being displaced
  full    against "relevant" + "relevant_new" (the new collections' pages
          that answer the question): the bar, no question may get worse

Answers (--answers): every question also goes through the real pipeline
(prepare_answer, then the chat model; nothing is written to the database).
Each answer is checked for the scripture references it should cite ("cites"
in questions.json), and, when Institute manual passages were used, for
citing at least one reference those passages discuss.

Comparisons re-score both runs with today's patterns. Questions tagged
"since": "phase-d" are new; the others are the existing ones whose older
sources must be kept.

Answer accuracy (--accuracy-compare, with --answers): the share of shown
source chips that are relevant, and of cited scripture references that the
shown sources' passages support (citations.check_references), against an
earlier --answers run. A question is worse on relevance when a smaller share
of its chips is relevant, or none is where one was.

Usage:
    uv run python scripts/eval_collections.py eval/accuracy_after.json --answers --accuracy-compare eval/accuracy_before.json
    uv run python scripts/eval_collections.py eval/phase_d_before.json
    uv run python scripts/eval_collections.py eval/phase_d_after.json --answers --compare eval/phase_d_before.json
    uv run python scripts/eval_collections.py eval/phase_d_tuning.json --tune --compare eval/phase_d_before.json

Costs a few cents: a routing call and an embedding for new questions, and
with --answers one or two chat calls per question.
"""

import argparse
import asyncio
import fnmatch
import inspect
import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

import src.backend.main as backend
from src.backend import costs
from src.backend.citations import check_references, split_used
from src.backend.database import get_session_factory
from src.backend.main import (
    CHAT_MODEL,
    Message,
    build_pgvector_bm25,
    describe_source,
    format_context,
)
from src.backend.retrieval.pgvector import GroupedRetriever, SqlTransport
from src.backend.source_links import source_link, source_link_for

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from eval_retrieval import CachedEmbeddings, prepare_inputs

QUESTIONS = PROJECT_ROOT / "tests" / "eval" / "questions.json"
# A scripture reference in an answer: "Alma 32:21", "D&C 121", "1 Nephi 4:10-18".
REFERENCE = re.compile(r"\b((?:[1-4] )?[A-Z][a-z]+(?: of [A-Z][a-z]+)?|D&C) (\d+)(?::\d+)?")


def score(sources: list[str], patterns: list[str]) -> tuple[int, int]:
    relevant = sum(any(fnmatch.fnmatch(s, p) for p in patterns) for s in sources)
    return relevant, len(sources) - relevant


def chapters(text: str) -> set[str]:
    """{"Alma 32", "D&C 121"} for every reference in the text."""
    text = text.replace("Doctrine and Covenants", "D&C")
    return {f"{book} {chapter}" for book, chapter in REFERENCE.findall(text)}


class Capturing:
    """The retriever, remembering the passages of the last search."""

    def __init__(self, inner):
        self.inner = inner
        self.last = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    async def ainvoke(self, query):
        self.last = await self.inner.ainvoke(query)
        return self.last


async def answer(item: dict, retriever: Capturing, chat, claim_model=None, escalation_model=None) -> dict:
    backend._INTENT_CACHE.clear()
    retriever.last = []
    spent_before, started = costs.spent(), time.perf_counter()
    history = [Message(**m) for m in item.get("history", [])]
    prepared = await backend.prepare_answer(item["question"], history, retriever, chat)
    raw, corrections, claim_check, verified = None, [], None, False
    shown = list(prepared.sources or [])
    shown_labels = [link.label for link in prepared.links or []]
    if prepared.fixed_answer is not None:
        text = prepared.fixed_answer
    else:
        text = raw = (await chat.ainvoke(prepared.llm_messages)).content
        finalize = getattr(backend, "finalize_answer", None)  # absent before the answer-accuracy change
        if finalize:
            params = inspect.signature(finalize).parameters
            if len(params) > 3:
                final = finalize(raw, prepared, claim_model or chat, escalation_model)
            else:
                final = finalize(raw, prepared, claim_model or chat) if len(params) > 2 else finalize(raw, prepared)
            if inspect.isawaitable(final):
                final = await final
            text, shown = final.answer, final.sources
            shown_labels = [link.label for link in final.links]
            corrections = [vars(c) for c in final.corrections]
            verified = getattr(final, "verified", False)
            claims = getattr(final, "claims", None)
            if claims is not None:
                claim_check = {key: getattr(claims, key) for key in (
                    "checked", "supported", "unsupported", "declined", "seconds", "input_tokens", "output_tokens")}
                claim_check["changes"] = [vars(c) for c in claims.changes]
                claim_check["escalated"] = getattr(final, "escalated", [])
    manual_refs = set()
    for doc in retriever.last if prepared.sources else []:
        if doc.metadata.get("source", "").startswith("institute_"):
            first = doc.page_content.split("\n\n", 2)
            manual_refs |= chapters(" ".join(first[:2]))  # the section line and its "Scriptures:" line
    cited = chapters(text)
    passages = [{"source": describe_source(d), "content": d.page_content,
                 "label": source_link_for(describe_source(d), d.metadata.get("title"), d.metadata.get("url")).label}
                for d in (retriever.last if prepared.sources else [])]
    result = {
        "intent": prepared.intent,
        "answer": text,
        "raw_answer": raw,  # the model's own output, before the USED line and reference checks
        "corrections": corrections,
        "claim_check": claim_check,
        "verified": verified,
        "labels": [link.label for link in prepared.links or []],
        "shown_sources": shown,  # the source chips under the answer
        "shown_labels": shown_labels,
        "passages": passages,  # what the model was given, for checking its references
        "cited_chapters": sorted(cited),
        "manual_chapters": sorted(manual_refs),
        "cites_manual_ref": bool(cited & manual_refs) if manual_refs else None,
        "usd": round(costs.spent() - spent_before, 6),  # routing, answer and claim check
        "seconds": round(time.perf_counter() - started, 2),
    }
    if item.get("cites"):
        result["cites_expected"] = any(c in text.replace("Doctrine and Covenants", "D&C") for c in item["cites"])
    return result


def cost_report(answers: dict, items: list[dict]) -> dict:
    """Measured USD per answer (routing, answer, claim checks), and the share
    of claim checks escalated to the larger model."""
    answered = [answers[i["id"]] for i in items
                if i["id"] in answers and i["kind"] != "chitchat" and i.get("expect") != "decline"]
    usd = sorted(a["usd"] for a in answered if "usd" in a)
    checks = [a["claim_check"] for a in answered if a.get("claim_check")]
    escalated = [c for c in checks if c.get("escalated")]
    report = {
        "answers": len(usd),
        "usd_per_answer": round(sum(usd) / len(usd), 6) if usd else None,
        "usd_max": usd[-1] if usd else None,
        "answers_per_day_for_0.10": int(0.10 / (sum(usd) / len(usd))) if usd and sum(usd) else None,
        "escalated": f"{len(escalated)}/{len(checks)}",
    }
    print(json.dumps(report))
    return report


def accuracy(answers: dict, items: list[dict]) -> dict:
    """Per question: shown sources that are relevant, and cited references
    that the shown sources' passages support (check_references)."""
    rows = {}
    for item in items:
        a = answers.get(item["id"])
        if not a or not a["passages"]:
            continue
        shown = a["shown_sources"]
        relevant = score(shown, patterns(item))[0] if item.get("relevant") else None
        shown_passages = [p["content"] for p in a["passages"] if p["source"] in shown]
        check = check_references(a["answer"], shown_passages)
        raw = check_references(split_used(a["raw_answer"])[0], [p["content"] for p in a["passages"]]) \
            if a.get("raw_answer") else check
        rows[item["id"]] = {"shown": len(shown), "relevant": relevant, "references": check.total,
                            "verified": check.verified, "raw_references": raw.total, "raw_verified": raw.verified,
                            "corrections": a.get("corrections", [])}
    return rows


def accuracy_report(before: dict, after: dict, items: list[dict]) -> dict:
    b, a = accuracy(before, items), accuracy(after, items)
    worse = []
    print(f"\n{'question':<36}{'relevant shown b→a':>20}{'refs verified b→a':>20}  corrections")
    for qid in a:
        if qid not in b:
            continue
        rb, ra = b[qid], a[qid]
        if rb["relevant"] is not None:
            precision_b = rb["relevant"] / rb["shown"] if rb["shown"] else 0
            precision_a = ra["relevant"] / ra["shown"] if ra["shown"] else 0
            if precision_a < precision_b or (rb["relevant"] and not ra["relevant"]):
                worse.append(qid)
        chips = f"{rb['relevant']}/{rb['shown']} → {ra['relevant']}/{ra['shown']}"
        refs = f"{rb['verified']}/{rb['references']} → {ra['verified']}/{ra['references']}"
        print(f"{qid:<36}{chips:>20}{refs:>20}  "
              + "; ".join(f"{c['original']} → {c['replacement'] or '(removed)'}" for c in ra["corrections"]))

    def total(rows, key, of):
        num = sum(r[key] or 0 for r in rows.values() if r["relevant"] is not None or key != "relevant")
        den = sum(r[of] for r in rows.values() if r["relevant"] is not None or key != "relevant")
        return {"count": f"{num}/{den}", "percent": round(100 * num / den, 1) if den else None}

    summary = {
        "relevant_shown_sources": {"before": total(b, "relevant", "shown"), "after": total(a, "relevant", "shown")},
        "verified_references": {"before": total(b, "verified", "references"), "after": total(a, "verified", "references"),
                                "after_model_output_before_checks": total(a, "raw_verified", "raw_references")},
        "corrections": sum(len(r["corrections"]) for r in a.values()),
        "relevance_worse": worse,
    }
    print(json.dumps(summary, indent=1))
    return summary


# Faithfulness is judged with the same labels as the app's claim check
# (claims.check_claims): gpt-4o-mini on every answer, and the larger gpt-4o on
# the hardest questions only, to keep evals within the AI budget. Eval only:
# the app never calls the judges.
#
# The judge has its own fixed prompt, the claim check's as of the budget eval
# (eval/budget_final.json), so changing the app's check prompt doesn't move
# the scores: runs stay comparable.
JUDGE_PROMPT = """You check an answer about Latter-day Saint teachings against the reference passages it was based on.

For each numbered sentence of the answer, decide:
S - supported: every fact in it (names, dates, numbers, places, events, quotations, scripture
    references, teachings) is stated in the passages or follows directly from them.
N - no factual claim: a greeting, thanks, transition, encouragement, an invitation to pray or
    ponder, a reminder that personal prayer and the Holy Spirit witness truth, a note that this
    is not an official Church resource, a suggested question, or a statement that the sources
    don't cover something.
U - unsupported: anything in it is not in the passages, or goes beyond or contradicts them.

Links between things: when a sentence says two distinct things are the same, or connects them
("the stones were the Urim and Thummim", "the seer stone was used to translate the plates", "X
was given as Y"), that link must be stated in ONE passage. If one passage mentions the first thing
and another the second, and none connects them, the sentence is U even if each part is supported:
fix it by dropping the link and keeping what a single passage says about each. The same goes for
a sentence that, read with the sentences before it, presents a different thing as part of what
the answer is about (in an answer about the 16 stones, "Additionally, these two stones will be
given unto thee" when no passage says those two are among the 16): U, fix "".

For each U sentence, give "fix": the sentence rewritten to state only what the passages support,
keeping its wording and tone as far as possible, or "" if nothing in it is supported.
Each passage starts with its source's name. Naming a listed source ("Gospel Topics explains",
"(Institute Manual: 1 Nephi 4:10)") is fine and never makes a sentence U; keep such names in fixes.
Judge only against the passages, never against your own knowledge."""

JUDGE_MODEL = "gpt-4o-mini"
HARD_JUDGE_MODEL = "gpt-4o"
HARD_QUESTIONS = (
    "bom-brother-of-jared", "stones-sixteen", "stones-urim-and-thummim", "stones-seer-stone-vs-urim",
    "cht-liberty-jail", "cht-emma-smith", "bom-moroni-promise", "bom-alma32-faith",
    "decline-lagos-population", "decline-world-cup-2024",
)
# An eval run stops answering once it has spent this much (costs.spent()).
DEFAULT_MAX_USD = 0.30


class BudgetExceeded(RuntimeError):
    pass


class BudgetGuard(BaseCallbackHandler):
    """Refuses a model call BEFORE it is made when its most it could cost
    (the prompt, plus max_output_tokens of answer), with what calls still
    running may cost, would take the run past --max-usd. So the cap is never
    crossed, by answers or by the judges."""

    raise_error = True  # LangChain then lets the refusal stop the call

    def __init__(self, model: str, max_output_tokens: int = 1000):
        self.model, self.max_output_tokens = model, max_output_tokens
        self.held: dict = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        text = sum(len(str(m.content)) for batch in messages for m in batch)
        most = costs.estimate_usd(self.model, text // 3 + 50, self.max_output_tokens)
        if costs.spent() + sum(HELD.values()) + most > BUDGET["max_usd"]:
            BUDGET["refused"] += 1
            raise BudgetExceeded(f"not calling {self.model}: ${costs.spent():.4f} spent, "
                                 f"${sum(HELD.values()):.4f} running, this call up to ${most:.4f}, "
                                 f"cap ${BUDGET['max_usd']:.2f}")
        HELD[run_id] = most

    def on_llm_end(self, response, *, run_id, **kwargs):
        HELD.pop(run_id, None)

    def on_llm_error(self, error, *, run_id, **kwargs):
        HELD.pop(run_id, None)


BUDGET = {"max_usd": DEFAULT_MAX_USD, "refused": 0}
HELD: dict = {}


def judged_model(name: str) -> ChatOpenAI:
    """A model whose calls are logged to the AI budget as eval spend (costs.py),
    and refused before the run would cross --max-usd (BudgetGuard)."""
    return ChatOpenAI(model=name, temperature=0, callbacks=[BudgetGuard(name), costs.CostCallback(name)])


# The app's claim-check timeout is for gpt-4o-mini inline; the larger judge,
# with many calls at once, needs longer or it times out and judges nothing.
JUDGE_TIMEOUT_SECONDS = 60.0
JUDGE_CONCURRENCY = 6


# Judgments from earlier runs (--judged), by judge model and answer: an answer
# with the same text and shown sources is not judged (or paid for) again.
JUDGED: dict[tuple[str, str, tuple[str, ...]], dict] = {}


def judged_key(model: str, a: dict) -> tuple[str, str, tuple[str, ...]]:
    return model, a["answer"], tuple(sorted(a["shown_sources"]))


def load_judged(path: Path) -> int:
    """Remember the judgments in an earlier --faithfulness-compare run, for its own answers."""
    run = json.loads(path.read_text(encoding="utf-8"))
    count = 0
    grounding = run.get("grounding", {}).get("faithfulness", {})
    for qid, r in grounding.get("per_question", {}).get("after", {}).items():
        if qid in run["answers"] and r.get("checked"):
            JUDGED[judged_key(grounding["judge"], run["answers"][qid])] = r
            count += 1
    hard = run.get("hard_questions", {})
    for qid, r in hard.get("per_question", {}).items():
        if qid in run["answers"] and r.get("checked"):
            JUDGED[judged_key(hard["judge"], run["answers"][qid])] = {k: r[k] for k in (
                "supported", "unsupported", "checked", "unsupported_sentences")}
            count += 1
    return count


async def faithfulness(answers: dict, judge) -> dict:
    """Per answer: claims the judge finds supported by the shown sources' passages."""
    from unittest.mock import patch

    from src.backend.claims import check_claims

    limit = asyncio.Semaphore(JUDGE_CONCURRENCY)
    model = getattr(judge, "model_name", None) or getattr(judge, "model", "")

    async def one(qid, a):
        if (known := JUDGED.get(judged_key(model, a))) is not None:
            return qid, known
        # Labelled like the app's own check, so "Gospel Topics explains..." can be judged too.
        shown_passages = [f"{p.get('label') or source_link(p['source']).label}\n{p['content']}"
                          for p in a["passages"] if p["source"] in a["shown_sources"]]
        if not shown_passages:
            return qid, None
        async with limit:
            check = await check_claims(a["answer"], shown_passages, judge, prompt=JUDGE_PROMPT)
        if not check.checked:
            print(f"  judge failed on {qid}", flush=True)
        return qid, {"supported": check.supported, "unsupported": check.unsupported, "checked": check.checked,
                     "unsupported_sentences": [c.sentence for c in check.changes]}

    with patch("src.backend.claims.CHECK_TIMEOUT_SECONDS", JUDGE_TIMEOUT_SECONDS):
        results = await asyncio.gather(*(one(qid, a) for qid, a in answers.items()))
    return {qid: r for qid, r in results if r is not None}


async def hard_questions_report(after: dict, items: list[dict], judge_model: str = HARD_JUDGE_MODEL) -> dict:
    """The hardest questions, judged by the larger model: an answer is faithful
    when every claim is supported; a decline question when it's declined."""
    from src.backend.claims import declined as is_decline

    by_id = {i["id"]: i for i in items}
    hard = [q for q in HARD_QUESTIONS if q in after]
    judged = await faithfulness({q: after[q] for q in hard if by_id[q].get("expect") != "decline"},
                                judged_model(judge_model))
    rows = {}
    for q in hard:
        if by_id[q].get("expect") == "decline":
            rows[q] = {"declined": is_decline(after[q]["answer"]), "faithful": is_decline(after[q]["answer"])}
        else:
            r = judged.get(q) or {"supported": 0, "unsupported": 0, "checked": False, "unsupported_sentences": []}
            rows[q] = {**r, "faithful": r["checked"] and r["unsupported"] == 0 and not is_decline(after[q]["answer"])}
    print(f"\nhard questions ({judge_model}):")
    for q, r in rows.items():
        detail = f"declined={r['declined']}" if "declined" in r else f"{r['supported']}/{r['supported'] + r['unsupported']}"
        print(f"  {q:<34} faithful={r['faithful']!s:<5} {detail}  {r.get('unsupported_sentences') or ''}")
    return {"judge": judge_model, "faithful": f"{sum(r['faithful'] for r in rows.values())}/{len(rows)}",
            "per_question": rows}


async def grounding_report(before: dict, after: dict, items: list[dict], judge_model: str = JUDGE_MODEL) -> dict:
    judge = judged_model(judge_model)
    fb, fa = await faithfulness(before, judge), await faithfulness(after, judge)

    def pooled(rows):
        s = sum(r["supported"] for r in rows.values())
        u = sum(r["unsupported"] for r in rows.values())
        return {"supported_claims": f"{s}/{s + u}", "percent": round(100 * s / (s + u), 1) if s + u else None,
                "answers_fully_supported": sum(1 for r in rows.values() if r["checked"] and not r["unsupported"]),
                "judge_failed": sum(1 for r in rows.values() if not r["checked"])}

    print(f"\n{'question':<36}{'faithful before':>16}{'faithful after':>16}  verified")
    for item in items:
        qid = item["id"]
        b, a = fb.get(qid), fa.get(qid)
        cell = lambda r: f"{r['supported']}/{r['supported'] + r['unsupported']}" if r else "-"
        print(f"{qid:<36}{cell(b):>16}{cell(a):>16}  {after[qid].get('verified', False)}")

    from src.backend.claims import declined as is_decline

    decline_items = [i for i in items if i.get("expect") == "decline"]
    declines = {i["id"]: {"declined_before": is_decline(before[i["id"]]["answer"]),
                          "declined_after": is_decline(after[i["id"]]["answer"]),
                          "sources_after": after[i["id"]]["shown_sources"],
                          "answer_after": after[i["id"]]["answer"]} for i in decline_items}
    answerable = [i["id"] for i in items if i.get("expect") != "decline" and i["kind"] != "chitchat"]
    over = [q for q in answerable if is_decline(after[q]["answer"])]
    checks = [a["claim_check"] for a in after.values() if a.get("claim_check") and a["claim_check"]["checked"]]
    seconds = sorted(c["seconds"] for c in checks)
    claim_model = backend.claim_check_model() if hasattr(backend, "claim_check_model") else CHAT_MODEL
    cost = [costs.estimate_usd(claim_model, c["input_tokens"], c["output_tokens"]) for c in checks]
    summary = {
        "faithfulness": {"before": pooled(fb), "after": pooled(fa), "judge": judge_model,
                         "per_question": {"before": fb, "after": fa}},
        "declines": {"before": f"{sum(d['declined_before'] for d in declines.values())}/{len(declines)}",
                     "after": f"{sum(d['declined_after'] for d in declines.values())}/{len(declines)}",
                     "per_question": declines},
        "answerable_questions_declined_after": over,
        "verified_after": f"{sum(1 for q in answerable if after[q].get('verified'))}/{len(answerable)}",
        "claim_check": {
            "model": claim_model,
            "answers_checked": len(checks),
            "seconds_median": round(seconds[len(seconds) // 2], 2) if seconds else None,
            "seconds_p90": round(seconds[int(len(seconds) * 0.9)], 2) if seconds else None,
            "usd_per_question_avg": round(sum(cost) / len(cost), 5) if cost else None,
            "claims_changed": sum(len(c["changes"]) for c in checks),
            "answers_replaced_by_not_found": sum(1 for c in checks if c["declined"]),
        },
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "declines"} |
                     {"declines": {k: v for k, v in summary["declines"].items() if k != "per_question"}}, indent=1))
    return summary


def export_human_review(path: Path, answers: dict, items: list[dict], count: int = 20) -> None:
    """A markdown file of answers and their sources, to check by hand."""
    order = [i for i in items if i["kind"] != "chitchat"]
    # Questions with things not to mix up, every new and decline question, then existing ones, up to `count`.
    picked = ([i for i in order if i.get("must_not_mix")] + [i for i in order if i.get("since") or i.get("expect")]
              + [i for i in order if not i.get("since")])
    picked = list({i["id"]: i for i in picked}.values())[:count]
    lines = ["# Answers to check by hand", "",
             "For each: is every statement supported by the sources listed? Are the sources the right ones?", ""]
    for n, item in enumerate(picked, start=1):
        a = answers[item["id"]]
        lines += [f"## {n}. {item['question']}", ""]
        if item.get("history"):
            lines += ["_Earlier in the chat:_ " + " / ".join(m["content"] for m in item["history"]), ""]
        if item.get("must_not_mix"):
            lines += [f"_Must not mix up:_ {item['must_not_mix']}", ""]
        lines += [a["answer"], "", f"**Verified against sources:** {'yes' if a.get('verified') else 'no'}", ""]
        lines += ["**Sources shown:**"] + [f"- {label}" for label in a.get("shown_labels", [])] + [""] \
            if a.get("shown_labels") else ["**Sources shown:** none", ""]
        changes = (a.get("claim_check") or {}).get("changes", []) + a.get("corrections", [])
        if changes:
            lines += ["**Changed by the checks:**"]
            lines += [f"- {c.get('sentence', c.get('original'))!r} -> {c.get('replacement') or '(removed)'!r}"
                      for c in changes] + [""]
        verdicts = "☐ all supported ☐ something unsupported ☐ wrong sources"
        lines += [f"**Your verdict:** {verdicts}" + (" ☐ mixes things up" if item.get("must_not_mix") else ""), ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")


def patterns(item: dict) -> list[str]:
    return item["relevant"] + item.get("relevant_new", [])


def compare(before: dict, after: dict, items: list[dict]) -> dict:
    """Per question: relevant/off-topic before and after (both scored with
    today's patterns), the verdict, and whether every older source was kept."""
    rows = {}
    for item in items:
        qid = item["id"]
        if qid not in after or qid not in before:
            continue
        b, a = score(before[qid]["sources"], patterns(item)), score(after[qid]["sources"], patterns(item))
        verdict = "WORSE" if a[0] < b[0] or a[1] > b[1] else ("same" if a == b else "better")
        kept = all(source in after[qid]["sources"] for source in before[qid]["sources"])
        rows[qid] = {"existing": item.get("since") != "phase-d", "before": b, "after": a,
                     "verdict": verdict, "older_sources_kept": kept}
    return rows


def summarise(rows: dict) -> dict:
    existing = [r for r in rows.values() if r["existing"]]
    new = [r for r in rows.values() if not r["existing"]]
    return {
        "existing_worse": [q for q, r in rows.items() if r["existing"] and r["verdict"] == "WORSE"],
        "older_sources_kept": f"{sum(r['older_sources_kept'] for r in existing)}/{len(existing)}",
        "new_relevant": sum(r["after"][0] for r in new),
        "new_off_topic": sum(r["after"][1] for r in new),
        "new_better": sum(r["verdict"] == "better" for r in new),
        "new_worse": [q for q, r in rows.items() if not r["existing"] and r["verdict"] == "WORSE"],
    }


async def search_all(retriever, searched: list[dict], inputs: dict) -> tuple[dict, float]:
    """Sources per question, and the average prompt tokens of the passages."""
    import tiktoken

    encoding = tiktoken.get_encoding("o200k_base")  # gpt-4o-mini's tokenizer
    retrieval, tokens = {}, []
    for item in searched:
        docs = await retriever.ainvoke(inputs[item["id"]]["query"])
        sources = list(dict.fromkeys(describe_source(d) for d in docs))
        labels = {}
        for d in docs:
            labels.setdefault(describe_source(d), source_link_for(describe_source(d), d.metadata.get("title"),
                                                                   d.metadata.get("url")).label)
        tokens.append(len(encoding.encode(format_context(docs))))
        retrieval[item["id"]] = {
            "query": inputs[item["id"]]["query"],
            "sources": sources,
            "labels": [labels[s] for s in sources],
            "strict": score(sources, item["relevant"]),
            "full": score(sources, patterns(item)),
        }
    return retrieval, sum(tokens) / len(tokens)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--answers", action="store_true", help="also generate and check full answers")
    parser.add_argument("--compare", type=Path, help="an earlier run to compare retrieval with")
    parser.add_argument("--faithfulness-compare", type=Path,
                        help="an earlier --answers run: judge claims, declines, claim-check cost (and accuracy)")
    parser.add_argument("--judge-model", default=JUDGE_MODEL, help=f"faithfulness judge (default {JUDGE_MODEL})")
    parser.add_argument("--hard-judge-model", default=HARD_JUDGE_MODEL,
                        help=f"judge for the hardest questions (default {HARD_JUDGE_MODEL})")
    parser.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD,
                        help=f"stop answering once this much is spent (default {DEFAULT_MAX_USD})")
    parser.add_argument("--judged", type=Path, action="append", default=[],
                        help="an earlier --faithfulness-compare run whose judgments are reused for identical answers")
    parser.add_argument("--human-review", type=Path, help="write 20 answers and their sources to this markdown file")
    parser.add_argument("--accuracy-compare", type=Path,
                        help="an earlier --answers run: compare shown-source relevance and verified references")
    parser.add_argument("--tune", action="store_true",
                        help="score study-group caps 2-4 x thresholds 0.55/0.60 against --compare")
    args = parser.parse_args()
    # Every OpenAI call below goes in the app's AI budget log, as eval spend
    # (once the app has created ai_cost_logs; until then it's only in the output).
    from sqlalchemy import inspect

    session_factory = get_session_factory()
    if session_factory is not None and inspect(session_factory.kw["bind"]).has_table("ai_cost_logs"):
        costs.configure(session_factory)
    else:
        print("ai_cost_logs doesn't exist yet: eval spend is kept in the output file only")
    costs.set_spending("eval")
    BUDGET["max_usd"] = args.max_usd
    for path in args.judged:
        print(f"reusing {load_judged(path)} judgments from {path}")

    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    searched = [i for i in items if i.get("relevant")]
    inputs = await prepare_inputs(searched, refresh=False)
    embeddings = CachedEmbeddings({v["query"]: v["embedding"] for v in inputs.values()})
    retriever = build_pgvector_bm25(SqlTransport(get_session_factory()), embeddings)  # exactly the app's
    print(f"retriever: {type(retriever).__name__}, passages: {retriever.chunk_counts()['vector']:,}")
    before = json.loads(args.compare.read_text(encoding="utf-8"))["retrieval"] if args.compare else None

    if args.tune:
        if not isinstance(retriever, GroupedRetriever) or before is None:
            sys.exit("--tune needs study collections and --compare")
        table = []
        for relative in (False, True):
          for cap in (2, 3, 4):
            for threshold in (0.55, 0.60):
                retriever.max_added, retriever.min_similarity, retriever.relative_to_core = cap, threshold, relative
                retrieval, avg_tokens = await search_all(retriever, searched, inputs)
                row = {"cap": cap, "threshold": threshold, "relative_to_core": relative,
                       "avg_prompt_tokens": round(avg_tokens),
                       **summarise(compare(before, retrieval, items)), "retrieval": retrieval}
                table.append(row)
                print(f"{'relative ' if relative else ''}cap {cap} min {threshold:.2f}: existing worse {len(row['existing_worse'])} "
                      f"{row['existing_worse']} | older kept {row['older_sources_kept']} | new rel/off "
                      f"{row['new_relevant']}/{row['new_off_topic']}, better {row['new_better']}, worse "
                      f"{row['new_worse']} | avg prompt tokens {row['avg_prompt_tokens']}", flush=True)
        args.output.write_text(json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {args.output}")
        return

    retrieval, avg_tokens = await search_all(retriever, searched, inputs)
    result = {"passages": retriever.chunk_counts()["vector"], "avg_prompt_tokens": round(avg_tokens),
              "retrieval": retrieval}

    if args.answers:
        # As the app answers and checks claims, with every call logged as eval spend.
        chat = ChatOpenAI(model=CHAT_MODEL, temperature=0, max_tokens=getattr(backend, "ANSWER_MAX_TOKENS", None),
                          callbacks=[BudgetGuard(CHAT_MODEL, getattr(backend, "ANSWER_MAX_TOKENS", 1000)),
                                     costs.CostCallback(CHAT_MODEL)])
        claim_model = judged_model(backend.claim_check_model()) if hasattr(backend, "claim_check_model") else None
        escalation = getattr(backend, "claim_escalation_model", lambda: None)()
        escalation_model = judged_model(escalation) if escalation else None
        live = Capturing(retriever)
        # Each answer is appended to a .jsonl beside the output as it's made, so a
        # run that's stopped part way resumes there without paying for them again.
        progress = args.output.with_suffix(".answers.jsonl")
        args.output.parent.mkdir(exist_ok=True)
        done = {}
        if progress.exists():
            for line in progress.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                done[row["id"]] = row["answer"]
            print(f"resuming: {len(done)} answers already in {progress}")
        with progress.open("a", encoding="utf-8") as out:
            for item in items:
                if item["id"] in done:
                    continue
                if costs.spent() >= args.max_usd:
                    sys.exit(f"Stopped: spent ${costs.spent():.4f}, over --max-usd ${args.max_usd:.2f}.")
                a = await answer(item, live, chat, claim_model, escalation_model)
                out.write(json.dumps({"id": item["id"], "answer": a}, ensure_ascii=False) + "\n")
                out.flush()
                done[item["id"]] = a
                print(f"  answered {item['id']:<36} ${a['usd']:.5f} {a['seconds']:>5.1f}s "
                      f"cites expected: {a.get('cites_expected', '-')!s:<5}", flush=True)
        result["answers"] = {i["id"]: done[i["id"]] for i in items if i["id"] in done}
        result["cost"] = cost_report(result["answers"], items)

    if args.faithfulness_compare and "answers" in result:
        earlier = json.loads(args.faithfulness_compare.read_text(encoding="utf-8"))["answers"]
        result["accuracy"] = accuracy_report(earlier, result["answers"], items)
        result["grounding"] = await grounding_report(earlier, result["answers"], items, args.judge_model)
        result["hard_questions"] = await hard_questions_report(result["answers"], items, args.hard_judge_model)
        print("(the earlier run:)")
        result["hard_questions_before"] = await hard_questions_report(earlier, items, args.hard_judge_model)
    if args.human_review and "answers" in result:
        export_human_review(args.human_review, result["answers"], items)

    if args.accuracy_compare and "answers" in result:
        earlier = json.loads(args.accuracy_compare.read_text(encoding="utf-8"))["answers"]
        result["accuracy"] = accuracy_report(earlier, result["answers"], items)

    if before is not None:
        rows = compare(before, retrieval, items)
        result["comparison"] = rows
        result["summary"] = summarise(rows)
        print(f"\n{'question':<36}{'before':>9}{'after':>9}  verdict  older sources kept")
        for qid, r in rows.items():
            before, after = "{}/{}".format(*r["before"]), "{}/{}".format(*r["after"])
            print(f"{qid:<36}{before:>9}{after:>9}  "
                  f"{r['verdict']:<7}  {r['older_sources_kept']}")
        print(json.dumps(result["summary"], indent=1))

    costs.flush()
    result["eval_usd"] = round(costs.spent(), 4)
    print(f"eval spend: ${costs.spent():.4f} (logged to ai_cost_logs as purpose=eval); "
          f"calls refused by the budget guard: {BUDGET['refused']}")
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
