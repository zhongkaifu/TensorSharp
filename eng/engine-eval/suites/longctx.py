"""Suite `longctx`: working with long documents, scored by program.

A document is generated for each size and language (evalcore/corpus.py) with facts planted at known depths, and the
model answers questions that need them. The document is the first part of the user message and the question its last
line, so the questions of one document share its prefix, as when a person asks several things about one file: an
engine that reuses the prefix answers the later questions without reading the document again, an engine that does not
pays the whole prompt for each. Both the answers and that cost are measured.

Scenarios and cells (metric definitions in README.md):

  depth         <lang>-<size>   one document, 3 x longctx.items questions:
                                retrieval    one planted fact (the access code of a named vault; the other vaults are
                                             distractors), planted at evenly spread depths
                                multihop     two or three planted facts that must be chained (keeper -> locker -> item
                                             [-> town]); the facts lie in a different order than the chain
                                aggregation  a sum over five planted invoices of one vendor, or a count of planted
                                             shipments to one city, among other vendors' and cities' entries
                                metrics: accuracy_retrieval / accuracy_multihop / accuracy_aggregation (passed / n),
                                first_question_ttft_s (the document is read), later_question_ttft_s (median; p95
                                beside it), later_cached_fraction, prompt_tokens
  decode        <size>          generation after the English document of that size (a summary, longctx.decode.tokens
                                tokens): decode_tok_s at depth, ttft_s (the prefix is the one the questions used)
  conversation  <lang>-<N>t     N turns about one document of longctx.conversation.tokens tokens; the model's own
                                answers stay in the history, as in a real chat: accuracy over the turns,
                                first_turn_ttft_s, later_turn_ttft_s (median, p95), later_cached_fraction, wall_s.
                                The request digest of every turn is stored, so the report can tell where two engines'
                                histories diverged (after a different answer).

Scoring (evalcore/mm_scoring.py): for a code, an item or a town the answer must name the expected one and none of the
other codes, items or towns planted in the same document (so listing every candidate does not pass); a number must be
the last standalone number of the answer.
"""
from __future__ import annotations

import random
import time

from evalcore import corpus, mm_scoring
from evalcore.util import fmt_k, nonce, percentile

NAME = "longctx"
MAX_TOKENS = 48

SYSTEM = {"en": "You answer questions about a document. Be exact and brief.",
          "zh": "你根据文档回答问题。回答要准确、简短。"}
FRAME = {"en": "Read the following document carefully.\n\n<document>\n{doc}\n</document>\n\n",
         "zh": "请仔细阅读下面的文档。\n\n<document>\n{doc}\n</document>\n\n"}
SUMMARY = "Write a detailed summary of the document above, chapter by chapter."

# Names the filler never uses (evalcore/corpus.py), so every planted fact is the only statement about its subject.
WORDS = {
    "en": {
        "vault": ["amber", "cobalt", "crimson", "ivory", "jade", "onyx", "saffron", "teal", "violet", "walnut", "pewter", "coral"],
        "keeper": ["Halvard Quince", "Imogen Tarrow", "Bertrand Loxley", "Seraphine Dott", "Quillon Marsh", "Ottilie Brandreth",
                   "Lysander Crewe", "Philippa Underhay", "Gideon Fairbairn", "Rosalind Thackeray", "Evander Pike", "Clementine Ashdown"],
        "item": ["jade figurine", "violin bow", "glass prism", "ivory chess set", "copper astrolabe", "silk banner",
                 "bronze sundial", "leather atlas", "pearl necklace", "marble bust", "silver flute", "amber rosary"],
        "town": ["Quellmouth", "Varnsby", "Ostrava Hollow", "Dunmarrow", "Tresco Vale", "Highmoor Cross", "Lindesfarne",
                 "Carrowkeel", "Brindlewick", "Stannary Gate", "Wexcombe", "Altamira Ford"],
        "vendor": ["Northgate Supply", "Fennimore & Sons", "Calloway Freight", "Bluewater Tools", "Harrowgate Paper",
                   "Sterling Glassworks", "Marlowe Timber", "Kingfisher Print"],
        "city": ["Oslo", "Lisbon", "Nairobi", "Lima", "Hanoi", "Tallinn", "Quito", "Dakar"],
        "goods": ["lamp oil", "roof slates", "seed potatoes", "copper wire", "window glass", "rope", "salt", "candles"],
    },
    "zh": {
        "vault": ["琥珀色", "钴蓝色", "绯红色", "象牙色", "翡翠色", "墨黑色", "橘黄色", "青绿色", "紫罗兰色", "胡桃色", "银灰色", "珊瑚色"],
        "keeper": ["欧阳明德", "司马文君", "上官云飞", "诸葛青松", "慕容雪晴", "皇甫嘉树", "令狐子衿", "东方若水", "端木春晖",
                   "公孙长卿", "夏侯清扬", "尉迟晚晴"],
        "item": ["翡翠摆件", "小提琴琴弓", "玻璃棱镜", "象牙棋盘", "铜制星盘", "丝绸旗帜", "青铜日晷", "皮面地图册", "珍珠项链",
                 "大理石半身像", "银质长笛", "琥珀念珠"],
        "town": ["泉口镇", "瓦恩斯堡", "空谷镇", "敦马洛", "翠谷镇", "高沼十字镇", "林岛镇", "卡罗基尔", "斑纹集", "锡矿门", "西谷镇", "阿尔塔渡"],
        "vendor": ["北门供应行", "冯氏父子商号", "顺达货运行", "碧水工具店", "和记纸业", "明辉玻璃厂", "马氏木材行", "翠鸟印务"],
        "city": ["奥斯陆", "里斯本", "内罗毕", "利马", "河内", "塔林", "基多", "达喀尔"],
        "goods": ["灯油", "屋瓦", "土豆种", "铜线", "窗玻璃", "绳索", "食盐", "蜡烛"],
    },
}


def build_items(seed, lang: str, items: int) -> tuple:
    """(facts, questions): facts = [(depth, paragraph)], questions = [{kind, question, expected, scorer, depths}].

    Everything follows from (seed, lang, items); the same call gives the same document inserts on every machine.
    """
    if not 1 <= items <= 8:
        raise ValueError("longctx.items must be 1..8 (the name lists hold that many distinct subjects)")
    rng = random.Random(corpus.stable_seed("longctx", seed, lang, items))
    w = {k: rng.sample(v, len(v)) for k, v in WORDS[lang].items()}
    zh = lang == "zh"
    facts, questions = [], []

    def plant(text, depth=None):
        depth = rng.uniform(0.03, 0.97) if depth is None else depth
        facts.append((depth, text))
        return round(depth, 3)

    # retrieval: one fact per item, at evenly spread depths (with jitter), each other item's fact a distractor
    for i in range(items):
        vault, code = w["vault"][i], str(rng.randint(100000, 999999))
        depth = min(0.97, max(0.03, (i + 0.5) / items + rng.uniform(-0.08, 0.08)))
        text = (f"备忘：{vault}保险库的密码是{code}。" if zh else
                f"Note for the record: the access code for the {vault} vault is {code}.")
        placed = plant(text, depth)
        questions.append({"kind": "retrieval", "expected": code, "scorer": "choice", "depths": [placed],
                          "question": (f"{vault}保险库的密码是多少？只回答密码。" if zh else
                                       f"What is the access code for the {vault} vault? Answer with only the code.")})

    codes = [q["expected"] for q in questions]
    for q in questions:
        q["options"] = codes

    # multihop: keeper -> locker -> item (-> town); odd items need the third hop
    lockers = rng.sample(range(11, 400), items)
    for i in range(items):
        keeper, item, town, locker = w["keeper"][i], w["item"][i], w["town"][i], lockers[i]
        hops = 3 if i % 2 else 2
        chain = [(f"{keeper}负责保管{locker}号储物柜。" if zh else f"{keeper} is the keeper of locker {locker}."),
                 (f"{locker}号储物柜里存放着一件{item}。" if zh else f"Locker {locker} holds the {item}."),
                 (f"那件{item}是由{town}捐赠的。" if zh else f"The {item} was donated by the town of {town}.")]
        order = list(range(3))
        rng.shuffle(order)
        depths = {}
        for index in order:           # planted in a shuffled order, at independent depths
            depths[index] = plant(chain[index])
        if hops == 2:
            question = (f"{keeper}保管的储物柜里存放的是什么物品？只回答物品名称。" if zh else
                        f"Which item is held in the locker kept by {keeper}? Answer with only the item.")
            expected = item
        else:
            question = (f"{keeper}保管的储物柜里的那件物品是由哪个城镇捐赠的？只回答城镇名称。" if zh else
                        f"Which town donated the item held in the locker kept by {keeper}? Answer with only the town's name.")
            expected = town
        questions.append({"kind": "multihop", "expected": expected, "scorer": "choice", "hops": hops,
                          "options": (w["item"] if hops == 2 else w["town"])[:items],
                          "depths": [depths[k] for k in range(hops)], "question": question})

    # aggregation: even items sum five invoices of one vendor, odd items count the shipments to one city
    serial = rng.sample(range(1000, 9999), 8 * items)
    for i in range(items):
        if i % 2 == 0:
            vendor = w["vendor"][i % len(w["vendor"])]
            amounts = [rng.randint(12, 95) * 10 for _ in range(5)]
            depths = []
            for amount in amounts:
                number = serial.pop()
                depths.append(plant(f"{vendor}开具的{number}号发票，金额为{amount}元。" if zh else
                                    f"Invoice {number} from {vendor} was for {amount} dollars."))
            questions.append({"kind": "aggregation", "expected": sum(amounts), "scorer": "number", "form": "sum",
                              "depths": depths,
                              "question": (f"{vendor}开具的所有发票的总金额是多少元？只回答数字。" if zh else
                                           f"What is the total, in dollars, of all invoices from {vendor}? "
                                           f"Answer with only the number.")})
        else:
            city = w["city"][i % len(w["city"])]
            count = rng.randint(3, 7)
            depths = []
            for _ in range(count):
                goods, day = rng.choice(w["goods"]), rng.randint(1, 28)
                depths.append(plant(f"{day}日，有一批{goods}发往{city}。" if zh else
                                    f"A shipment of {goods} left for {city} on day {day} of the month."))
            questions.append({"kind": "aggregation", "expected": count, "scorer": "number", "form": "count",
                              "depths": depths,
                              "question": (f"文档中一共提到多少批发往{city}的货物？只回答数字。" if zh else
                                           f"How many shipments to {city} does the document mention? "
                                           f"Answer with only the number.")})
    return facts, questions


def build_document(seed, lang: str, chars: int, items: int) -> tuple:
    """(document text, questions with the actual depth of every planted fact)."""
    facts, questions = build_items(seed, lang, items)
    text, placed = corpus.document(f"longctx/{seed}/{lang}", chars, lang, facts)
    lookup = {}
    for (depth, _), where in zip(facts, placed):
        lookup[round(depth, 3)] = where["actual_depth"]
    for q in questions:
        q["actual_depths"] = [lookup.get(d, d) for d in q["depths"]]
    return text, questions


def grade(question: dict, answer: str, lang: str) -> tuple:
    if question["scorer"] == "number":
        return mm_scoring.score_number(answer, question["expected"])
    return mm_scoring.score_choice(answer, question["expected"], question["options"])


def messages_for(lang: str, tag: str, document: str, question: str) -> list:
    return [{"role": "system", "content": SYSTEM[lang]},
            {"role": "user", "content": f"[{tag}]\n" + FRAME[lang].format(doc=document) + question}]


def cached_fraction(replies) -> list:
    return [r.cached_tokens / r.prompt_tokens for r in replies
            if r.ok and r.cached_tokens is not None and r.prompt_tokens]


def run(ctx):
    documents = {}

    def document(size, lang):
        key = (size, lang)
        if key not in documents:
            documents[key] = build_document(size, lang, ctx.chars_for(size, lang), int(ctx.p("longctx.items", 4)))
        return documents[key]

    if ctx.want("depth"):
        depth(ctx, document)
    if ctx.want("decode"):
        decode(ctx, document)
    if ctx.want("conversation"):
        conversation(ctx)


# -- questions at depth -------------------------------------------------------------------------------------------------
def depth(ctx, document):
    rec = ctx.rec
    for lang in ctx.p("longctx.langs", ["en", "zh"]):
        broken = None
        for size in ctx.p("longctx.sizes", []):
            case = f"{lang}-{fmt_k(size)}"
            if rec.done(NAME, "depth", case):
                continue
            if not ctx.fits(size, MAX_TOKENS):
                rec.skip(NAME, "depth", case, f"exceeds the launch context ({ctx.ctx_tokens} tokens)")
                continue
            if broken:
                rec.skip(NAME, "depth", case, f"not run: the {broken} document failed")
                continue
            text, questions = document(size, lang)
            tag = nonce("longctx", lang, size)
            replies, passed = [], {"retrieval": [0, 0], "multihop": [0, 0], "aggregation": [0, 0]}
            for index, q in enumerate(questions):
                reply = ctx.client.chat(messages_for(lang, tag, text, q["question"]), max_tokens=MAX_TOKENS)
                replies.append(reply)
                ok, why = grade(q, reply.text, lang) if reply.ok else (False, "request failed")
                passed[q["kind"]][1] += 1
                passed[q["kind"]][0] += bool(ok)
                rec.sample(NAME, "depth", case, question=index, task=q["kind"], hops=q.get("hops"), form=q.get("form"),
                           depths=q["actual_depths"], expected=q["expected"], ok=bool(ok), why=why,
                           nominal_tokens=size, lang=lang, **reply.row())
                if not reply.ok:
                    break
            good = [r for r in replies if r.ok]
            failed = len(replies) - len(good)
            for kind, (ok_count, total) in passed.items():
                rec.score(NAME, "depth", case, f"accuracy_{kind}", ok_count, total, failed=failed)
            rec.metric(NAME, "depth", case, "first_question_ttft_s", [r.ttft_s for r in good[:1]], unit="s", better="lower")
            later = [r.ttft_s for r in good[1:]]
            rec.metric(NAME, "depth", case, "later_question_ttft_s", later, unit="s", better="lower",
                       p95=percentile(later, 0.95))
            rec.metric(NAME, "depth", case, "later_cached_fraction", cached_fraction(good[1:]), unit="fraction",
                       better="higher")
            rec.metric(NAME, "depth", case, "prompt_tokens", [r.prompt_tokens for r in good], unit="tokens")
            if failed:
                broken = fmt_k(size)
                rec.fail(NAME, "depth", case, next(r.error for r in replies if not r.ok))
            else:
                rec.end(NAME, "depth", case)


# -- generation after a long prompt -------------------------------------------------------------------------------------
def decode(ctx, document):
    rec = ctx.rec
    tokens, repeats = int(ctx.p("longctx.decode.tokens", 256)), int(ctx.p("longctx.decode.repeats", 3))
    broken = None
    for size in ctx.p("longctx.sizes", []):
        case = fmt_k(size)
        if rec.done(NAME, "decode", case):
            continue
        if not ctx.fits(size, tokens):
            rec.skip(NAME, "decode", case, f"exceeds the launch context ({ctx.ctx_tokens} tokens)")
            continue
        if broken:
            rec.skip(NAME, "decode", case, f"not run: the {broken} document failed")
            continue
        text, _ = document(size, "en")
        messages = messages_for("en", nonce("longctx", "en", size), text, SUMMARY)
        ctx.client.chat(messages, max_tokens=8)     # unmeasured: the document is read (or found in the cache) here
        replies = []
        for repeat in range(repeats):
            reply = ctx.client.chat(messages, max_tokens=tokens)
            replies.append(reply)
            rec.sample(NAME, "decode", case, repeat=repeat, nominal_tokens=size, max_tokens=tokens, **reply.row())
            if not reply.ok:
                break
        good = [r for r in replies if r.ok]
        failed = len(replies) - len(good)
        rec.metric(NAME, "decode", case, "decode_tok_s", [r.decode_tok_s for r in good], unit="tok/s", better="higher",
                   failed=failed)
        rec.metric(NAME, "decode", case, "ttft_s", [r.ttft_s for r in good], unit="s", better="lower", failed=failed)
        rec.metric(NAME, "decode", case, "prompt_tokens", [r.prompt_tokens for r in good], unit="tokens")
        if failed:
            broken = case
            rec.fail(NAME, "decode", case, next(r.error for r in replies if not r.ok))
        else:
            rec.end(NAME, "decode", case)


# -- a long conversation over one document ------------------------------------------------------------------------------
def conversation_plan(lang: str, chars: int, turns: int) -> tuple:
    """(document, [question dicts]) for a conversation of `turns` turns: the questions cycle through the three kinds."""
    items = min(8, max(2, (turns + 2) // 3))
    text, questions = build_document(f"conversation/{turns}", lang, chars, items)
    by_kind = {k: [q for q in questions if q["kind"] == k] for k in ("retrieval", "multihop", "aggregation")}
    plan = []
    for i in range(turns):
        kind = ("retrieval", "multihop", "aggregation")[i % 3]
        plan.append(by_kind[kind][(i // 3) % len(by_kind[kind])])
    return text, plan


def conversation(ctx):
    rec = ctx.rec
    turns = int(ctx.p("longctx.conversation.turns", 18))
    size = int(ctx.p("longctx.conversation.tokens", 24000))
    for lang in ctx.p("longctx.langs", ["en", "zh"]):
        case = f"{lang}-{turns}t"
        if rec.done(NAME, "conversation", case):
            continue
        if not ctx.fits(size + turns * (MAX_TOKENS + 60), MAX_TOKENS):
            rec.skip(NAME, "conversation", case, f"exceeds the launch context ({ctx.ctx_tokens} tokens)")
            continue
        text, plan = conversation_plan(lang, ctx.chars_for(size, lang), turns)
        messages = messages_for(lang, nonce("conversation", lang, turns), text, plan[0]["question"])
        replies, passed, started = [], 0, time.perf_counter()
        for turn, q in enumerate(plan):
            if turn:
                messages.append({"role": "user", "content": q["question"]})
            reply = ctx.client.chat(messages, max_tokens=MAX_TOKENS)
            replies.append(reply)
            ok, why = grade(q, reply.text, lang) if reply.ok else (False, "request failed")
            passed += bool(ok)
            rec.sample(NAME, "conversation", case, turn=turn + 1, task=q["kind"], expected=q["expected"], ok=bool(ok),
                       why=why, lang=lang, **reply.row())
            if not reply.ok:
                break
            messages.append({"role": "assistant", "content": reply.text})
        wall = time.perf_counter() - started
        good = [r for r in replies if r.ok]
        failed = len(replies) - len(good)
        rec.score(NAME, "conversation", case, "accuracy", passed, len(plan), failed=failed)
        rec.metric(NAME, "conversation", case, "first_turn_ttft_s", [r.ttft_s for r in good[:1]], unit="s", better="lower")
        later = [r.ttft_s for r in good[1:]]
        rec.metric(NAME, "conversation", case, "later_turn_ttft_s", later, unit="s", better="lower",
                   p95=percentile(later, 0.95))
        rec.metric(NAME, "conversation", case, "later_cached_fraction", cached_fraction(good[1:]), unit="fraction",
                   better="higher")
        rec.metric(NAME, "conversation", case, "wall_s", [wall], unit="s", better="lower")
        rec.metric(NAME, "conversation", case, "prompt_tokens_last_turn", [r.prompt_tokens for r in good[-1:]], unit="tokens")
        if failed:
            rec.fail(NAME, "conversation", case, next(r.error for r in replies if not r.ok))
        else:
            rec.end(NAME, "conversation", case)
