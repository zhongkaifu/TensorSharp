"""Deterministic filler text (English and Chinese) built from a seed: the harness's own corpus.

Prompts must be the same bytes for every engine and on every machine, of any length, without a download and without
text a model may have memorized. So the corpus is generated: grammatical sentences from templates and word lists, grouped
into paragraphs and chapters of an invented chronicle. The same (seed, language, size) always gives the same string
(only `random.Random(seed)` with integer seeds is used: its stream is stable across Python versions).

document() also plants given paragraphs at given depths, which is how the long-context tasks hide their facts. The filler
never mentions the things those tasks ask about (see RESERVED): codes, vaults, badges, invoices, shipments, lockers.
"""
from __future__ import annotations

import hashlib
import random

RESERVED = ("code", "vault", "badge", "invoice", "shipment", "locker", "password", "密码", "保险库", "徽章", "发票", "货运", "储物柜")

EN = {
    "person": ["Mara Ellison", "Tobias Renner", "Ilse Okafor", "Dunstan Vale", "Priya Halloran", "Corin Asher",
               "Leona Marsh", "Henrik Soto", "Amalia Brandt", "Jonas Whitlock", "Sunniva Clarke", "Rafael Dunmore",
               "Edda Lindqvist", "Marcus Tolliver", "Yara Benedek", "Oskar Fennimore", "Celia Hargrave", "Anton Rusk",
               "Nadia Verhoeven", "Lucan Pryce", "Greta Holloway", "Emeric Stroud", "Farah Linton", "Bram Castellan",
               "Odette Kimura", "Silas Northcott", "Wren Abernathy", "Caspian Roe", "Mirela Voss", "Tadeo Farrow"],
    "place": ["Brackwater", "Port Ansel", "Greyholm", "Vennmoor", "Saltmere", "Kestrel Point", "Ashby Fen", "Dunlow",
              "Marrow Bay", "Thistledown", "Oldcastle Reach", "Larkspur Hill", "Winterbourne", "Fallowmere", "Corvid Gap",
              "Hollin Cross", "Sandover", "Pell Harbour", "Rookfield", "Emberly"],
    "facility": ["lighthouse", "weather station", "library", "boat shed", "observatory", "bakery", "ferry terminal",
                 "greenhouse", "town archive", "signal tower", "workshop", "reading room", "pump house", "schoolhouse",
                 "market hall", "tide gauge", "clock tower", "seed bank", "print shop", "infirmary"],
    "object": ["barometer", "ledger", "lantern", "telescope", "rain gauge", "ferry timetable", "survey map", "water pump",
               "copper kettle", "radio mast", "bell rope", "seed catalogue", "tide table", "stone bridge", "weather vane",
               "oak door", "brass compass", "wind turbine", "footpath", "harbour wall", "old piano", "field notebook"],
    "team": ["harbour crew", "survey party", "night shift", "repair team", "school committee", "garden society",
             "ferry operators", "archive volunteers", "weather observers", "bridge inspectors"],
    "adj": ["weathered", "narrow", "quiet", "crooked", "freshly painted", "half-forgotten", "sturdy", "rusted",
            "borrowed", "well-used", "enormous", "delicate", "damp", "sunlit", "ancient", "makeshift"],
    "verb_pp": ["repaired", "catalogued", "measured", "repainted", "moved", "inspected", "replaced", "cleaned",
                "photographed", "rebuilt", "tested", "sketched"],
    "weather": ["the autumn fog", "a northerly gale", "the first frost", "heavy spring rain", "a long dry spell",
                "the midsummer heat", "sleet from the east", "the evening mist"],
    "season": ["spring", "summer", "autumn", "winter"],
    "weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "document": ["harbour log", "parish register", "station diary", "minutes of the council", "surveyor's report",
                 "ferry manifest", "school almanac", "gardeners' journal"],
    "event": ["evening tide", "market day", "council meeting", "harvest fair", "first ferry", "school recital",
              "lantern walk", "boat race"],
    "habit": ["opens late", "falls silent", "fills with visitors", "is closed to the public", "needs extra hands",
              "runs on a shorter schedule", "is checked twice a day"],
    "topic": ["the cost of timber", "the new timetable", "the state of the sea wall", "last year's harvest",
              "the missing survey markers", "the price of lamp oil", "the route of the coastal path",
              "the repairs to the roof"],
}

EN_TEMPLATES = [
    "On {weekday} morning, {person} walked from {place} to the {facility} and checked the {object} before the {event}.",
    "The {adj} {object} beside the {facility} had been {verb_pp} by {person} during the {season} of {year}.",
    "According to the {document}, the {team} spent {n} days at {place} before the {object} could be {verb_pp}.",
    "{person} noted that the {facility} in {place} usually {habit} when {weather} arrives.",
    "Nobody in {place} could say who had first {verb_pp} the {object}, though {person} had a theory about it.",
    "After the {event}, the {team} gathered in the {facility} to talk about {topic}.",
    "It took {person} and {person2} most of {weekday} to carry the {adj} {object} up to the {facility}.",
    "The road between {place} and {place2} runs past a {adj} {facility} that {habit} in {season}.",
    "When {weather} reached {place}, the {team} moved the {object} into the {facility} for safekeeping.",
    "{person} kept a {adj} notebook in which every visit to the {facility} was written down, {n} entries in all.",
    "In {year} the {facility} at {place} was rebuilt, and the {object} was {verb_pp} at the same time.",
    "Visitors to {place} are often told about the {adj} {object}, which {person} still looks after.",
    "The {document} for {year} records {n} separate discussions about {topic}.",
    "Before the {event}, {person} asked the {team} whether the {object} had been {verb_pp} yet.",
    "A letter from {place2} arrived on {weekday}, asking {person} for advice about {topic}.",
    "The {team} agreed that the {facility} should stay open through {season}, whatever {weather} might bring.",
    "{person} remembered that the {object} had once stood in {place2}, long before the {facility} was built.",
    "Every {weekday} the {team} met {person} at the {facility} and walked the length of the {object}.",
    "By the {season} of {year}, {topic} had become the main worry of the {team} in {place}.",
    "The {adj} {facility} on the edge of {place} is where {person} first learned to read a {object}.",
    "Because of {weather}, the {event} was moved from the {facility} to the far side of {place}.",
    "{person} and {person2} disagreed about {topic}, and the {document} gives both of their arguments in full.",
    "It is {n} minutes on foot from the {facility} to the {object}, or so {person} always claimed.",
    "Children from {place} still visit the {facility} each {season} to see how the {object} is {verb_pp}.",
    "The {team} left {place2} at dawn and reached the {facility} just as {weather} set in.",
    "What {person} wrote about {topic} in {year} was later copied into the {document} word for word.",
    "Some evenings the {facility} was so quiet that {person} could hear the {object} from across {place}.",
    "The {team} counted {n} loose stones in the {object} and reported each one to {person}.",
    "For {n} years the {adj} {object} hung in the {facility}, until {person} had it {verb_pp}.",
    "Travellers heading for {place2} were advised to wait at the {facility} until {weather} had passed.",
]

EN_TITLES = ["The {adj} {object}", "A {season} in {place}", "{person} and the {team}", "Notes on {topic}",
             "The {facility} at {place}", "After the {event}"]

ZH = {
    "person": ["林晓梅", "陈志远", "王海燕", "赵明轩", "刘思雨", "周国栋", "吴静怡", "郑浩然", "孙丽华", "钱文博",
               "何雨桐", "冯建国", "许梦洁", "邓子涵", "曹秋生", "彭雅琴", "苏景行", "蒋欣然", "韩松涛", "叶知秋",
               "方若兰", "石磊", "卢晨曦", "田野", "贺兰亭", "龚立新"],
    "place": ["青石镇", "白鹭湾", "松岭村", "临江渡", "云雾山", "柳溪乡", "望海角", "古槐巷", "梅花坞", "金沙滩",
              "竹林桥", "落霞坡", "桃源里", "石门峡", "清水塘", "栖凤岭"],
    "facility": ["灯塔", "气象站", "图书馆", "码头", "天文台", "面包房", "渡口", "温室", "档案馆", "钟楼",
                 "工坊", "阅览室", "泵房", "小学", "集市", "种子库", "印刷所", "卫生所"],
    "object": ["气压计", "账本", "马灯", "望远镜", "雨量筒", "渡船时刻表", "测绘图", "水泵", "铜壶", "天线杆",
               "钟绳", "潮汐表", "石桥", "风向标", "木门", "罗盘", "风车", "石板路", "海堤", "旧钢琴", "野外笔记本"],
    "team": ["码头工人", "测绘队", "夜班组", "维修队", "校务委员会", "园艺社", "渡船员", "档案志愿者", "气象观测员", "桥梁巡检员"],
    "adj": ["陈旧的", "狭窄的", "安静的", "歪斜的", "新刷过漆的", "几乎被人遗忘的", "结实的", "生锈的", "借来的",
            "用了多年的", "巨大的", "精巧的", "潮湿的", "洒满阳光的", "古老的", "临时搭起的"],
    "verb": ["修好", "登记", "测量", "重新粉刷", "搬走", "检查", "更换", "清理", "拍照", "重建", "测试", "画下来"],
    "weather": ["秋天的大雾", "北风", "第一场霜", "春天的大雨", "漫长的旱季", "盛夏的酷暑", "东边来的雨夹雪", "傍晚的薄雾"],
    "season": ["春天", "夏天", "秋天", "冬天"],
    "weekday": ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"],
    "document": ["码头日志", "村志", "站务日记", "议事记录", "测绘报告", "渡船清单", "学校年鉴", "园艺手记"],
    "event": ["晚潮", "赶集日", "村民大会", "丰收节", "头班渡船", "学校汇演", "灯会", "龙舟赛"],
    "habit": ["开门很晚", "变得格外安静", "挤满了游客", "不对外开放", "需要更多人手", "缩短开放时间", "每天要检查两次"],
    "topic": ["木材的价格", "新的时刻表", "海堤的状况", "去年的收成", "丢失的测量标记", "灯油的价钱", "沿海小路的走向", "屋顶的修缮"],
}

ZH_TEMPLATES = [
    "{weekday}早上，{person}从{place}步行到{facility}，在{event}之前检查了{object}。",
    "{facility}旁边那个{adj}{object}，是{person}在{year}年{season}{verb}的。",
    "根据{document}的记载，{team}在{place}待了{n}天，才把{object}{verb}。",
    "{person}注意到，每当{weather}来临，{place}的{facility}总是{habit}。",
    "{place}没有人说得清是谁最先把{object}{verb}的，不过{person}对此有自己的看法。",
    "{event}结束以后，{team}聚在{facility}里讨论{topic}。",
    "{person}和{person2}花了{weekday}大半天，才把{adj}{object}抬到{facility}。",
    "从{place}到{place2}的路上要经过一座{adj}{facility}，它在{season}{habit}。",
    "{weather}到达{place}的时候，{team}把{object}搬进了{facility}妥善保管。",
    "{person}有一个{adj}本子，每次去{facility}都会记上一笔，前后一共{n}条。",
    "{year}年，{place}的{facility}重新修建，{object}也在那时被{verb}。",
    "来{place}的客人常常听人说起那个{adj}{object}，至今仍由{person}照看。",
    "{year}年的{document}里，记录了{n}次关于{topic}的讨论。",
    "{event}开始之前，{person}问{team}，{object}是不是已经{verb}了。",
    "{weekday}从{place2}寄来一封信，向{person}请教{topic}。",
    "{team}一致认为，无论{weather}如何，{facility}在{season}都应该照常开放。",
    "{person}记得，早在{facility}建成以前，{object}曾经放在{place2}。",
    "每逢{weekday}，{team}都会在{facility}和{person}碰面，然后沿着{object}走上一遍。",
    "到了{year}年{season}，{topic}已经成了{place}{team}最操心的事情。",
    "{place}边上那座{adj}{facility}，正是{person}第一次学会使用{object}的地方。",
    "因为{weather}，{event}从{facility}改到了{place}的另一头。",
    "{person}和{person2}对{topic}意见不一，{document}把两个人的理由都完整地记了下来。",
    "从{facility}走到{object}要{n}分钟，至少{person}一直是这么说的。",
    "{place}的孩子们每年{season}还会去{facility}，看{object}是怎样被{verb}的。",
    "{team}天一亮就离开{place2}，赶到{facility}的时候正好遇上{weather}。",
    "{person}在{year}年写下的关于{topic}的那段话，后来被原样抄进了{document}。",
    "有些夜晚{facility}非常安静，{person}隔着整个{place}都能听见{object}的声音。",
    "{team}在{object}上数出了{n}处松动的地方，并且逐一报告给了{person}。",
]

ZH_TITLES = ["{adj}{object}", "{place}的{season}", "{person}与{team}", "关于{topic}", "{place}的{facility}", "{event}之后"]


def stable_seed(*parts) -> int:
    """An integer seed from any values (hash() is salted per process; this is not)."""
    return int.from_bytes(hashlib.sha256("/".join(str(p) for p in parts).encode("utf-8")).digest()[:8], "big")


def _fill(template: str, words: dict, rng: random.Random) -> str:
    values = {}
    for key, options in words.items():
        values[key] = rng.choice(options)
    values["person2"] = rng.choice([p for p in words["person"] if p != values["person"]])
    values["place2"] = rng.choice([p for p in words["place"] if p != values["place"]])
    values["year"] = rng.randint(1871, 1968)
    values["n"] = rng.randint(3, 48)
    text = template.format(**values)
    return text[0].upper() + text[1:]


def paragraphs(seed, lang: str = "en"):
    """An endless stream of paragraphs; every ninth one is a chapter heading."""
    rng = random.Random(stable_seed("corpus", seed, lang))
    words, templates, titles = (EN, EN_TEMPLATES, EN_TITLES) if lang == "en" else (ZH, ZH_TEMPLATES, ZH_TITLES)
    chapter = 0
    while True:
        chapter += 1
        title = _fill(rng.choice(titles), words, rng)
        yield (f"Chapter {chapter}: {title}" if lang == "en" else f"第{chapter}章 {title}")
        for _ in range(8):
            sentences = [_fill(rng.choice(templates), words, rng) for _ in range(rng.randint(3, 6))]
            yield (" " if lang == "en" else "").join(sentences)


def prose(seed, chars: int, lang: str = "en") -> str:
    """About `chars` characters of filler: whole paragraphs, never more than `chars`, at least one paragraph."""
    out, size = [], 0
    for paragraph in paragraphs(seed, lang):
        if out and size + len(paragraph) + 2 > chars:
            break
        out.append(paragraph)
        size += len(paragraph) + 2
    return "\n\n".join(out)


def document(seed, chars: int, lang: str = "en", inserts=()) -> tuple:
    """Filler of about `chars` characters with paragraphs planted at given depths.

    inserts: [(depth, text)], depth in [0, 1] = where in the document the paragraph goes (0 start, 1 end).
    Returns (text, placed) where placed = [{"depth", "offset", "actual_depth"}] in the order of `inserts`.
    The planted paragraphs count toward the size, so the document stays near `chars` however many are planted.
    """
    budget = max(0, chars - sum(len(t) + 2 for _, t in inserts))
    filler = prose(seed, budget, lang).split("\n\n")
    total = len(filler)
    slots = {}
    for index, (depth, text) in enumerate(inserts):
        slots.setdefault(min(total, max(0, round(depth * total))), []).append((index, text))
    parts, offsets, size = [], {}, 0
    for position in range(total + 1):
        for index, text in slots.get(position, []):
            offsets[index] = size
            parts.append(text)
            size += len(text) + 2
        if position < total:
            parts.append(filler[position])
            size += len(filler[position]) + 2
    text = "\n\n".join(parts)
    placed = [{"depth": inserts[i][0], "offset": offsets[i], "actual_depth": round(offsets[i] / max(1, len(text)), 4)}
              for i in range(len(inserts))]
    return text, placed
