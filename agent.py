"""살까 말까 판별기: 분류 -> 정보 추출 -> 넘기기 판단 -> 범주별 처리.

    python agent.py "오늘까지 70% 세일이래! 운동화 8만9천원인데 살까?"
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from pydantic import BaseModel, Field

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

ROUTER_MODEL = "gpt-5.6-luna"    # 분류와 정보 추출: 호출이 많아 빠르고 싼 모델
DECISION_MODEL = "gpt-6-luna"    # Decisions API
ANSWER_MODEL = "gpt-5.6-terra"   # 범주별 처리: 한 단계 위 모델

CATEGORIES = ["NEED", "WANT", "IMPULSE", "OTHER"]
CATEGORY_NAMES = {"NEED": "필요", "WANT": "취향", "IMPULSE": "충동", "OTHER": "범위 밖"}
ACTIONS = ["HANDLE", "ASK", "HUMAN", "OUT_OF_SCOPE"]

CONF_THRESHOLD = 0.6             # 이보다 낮으면 사람 확인 (조정용으로 정한다)
PRICE_LIMIT = 1_000_000          # 이 금액 이상이면 사람 확인
SHORT_DAYS = 3                   # 고민한 기간이 이 이하면 아직 충동으로 본다
# 외화 1단위의 원화 값. 시세가 아니라 판단용 고정값이다
EXCHANGE_RATES = {"USD": 1500, "JPY": 10, "EUR": 1700, "CNY": 200, "GBP": 2000}

QUEUE_PATH = ROOT / "logs" / "handoff_queue.jsonl"


@lru_cache(maxsize=1)
def client() -> OpenAI:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(".env 파일의 OPENAI_API_KEY 가 비어 있습니다.")
    return OpenAI(timeout=60, max_retries=3)


def guide_section(number: int) -> str:
    """판별 기준 문서에서 '## n.' 장 하나만 꺼낸다."""
    text = (ROOT / "docs" / "buying_guide.md").read_text(encoding="utf-8")
    for part in re.split(r"\n(?=## )", text):
        if part.startswith(f"## {number}. "):
            return part.strip()
    raise ValueError(f"기준 문서에 {number}장이 없습니다.")


class State(TypedDict, total=False):
    text: str                 # 입력
    router: str               # rules | llm | decisions
    threshold: float          # 확신도 기준
    tone: str                 # 말투: T(사실 중심) | F(공감 먼저)
    category: str             # classify
    confidence: float         # classify
    reason: str               # classify
    facts: dict               # check
    action: str               # gate
    action_reason: str        # gate
    result: dict              # 범주별 처리 결과
    guide: str                # 처리에 쓴 기준 문서 장
    tool_calls: list          # 처리 중 호출한 도구
    timings: dict             # 단계별 걸린 시간(초)


# ---------------------------------------------------------------- 1. 라우터

ROUTE_GUIDES = {
    "v1": """너는 '사고 싶은 것'에 관한 글을 읽고 범주 하나를 고른다.

- NEED: 지금 쓰는 것이 고장 났거나, 다 썼거나, 없어서 생활·일·공부에 실제 지장이 있다.
- WANT: 지금 것으로도 되지만 더 좋은 것, 새 취미, 갖고 싶은 마음 때문에 산다. 급한 사정이나 외부의 재촉은 없다.
- IMPULSE: 할인, 마감, 한정판, 광고, 유행, 남들이 사서, 기분(스트레스·보상) 때문에 당장 사고 싶다.
- OTHER: 구매 고민이 아니다. 잡담, 일반 질문, 이미 산 물건의 배송·환불 문의 등.

겹칠 때의 우선순위:
1. 실제 고장·소진·지장이 적혀 있으면 NEED. 할인이 함께 언급되어도 NEED다.
2. 고장·소진·지장이 없고 할인·마감·유행·기분이 사려는 이유이면 IMPULSE.
3. 나머지 구매 고민은 WANT.""",
    # v2: 사람이 라벨을 검토하며 정한 기준(대체품과 느낌은 IMPULSE, 전부터 원한 것은 WANT) 반영
    "v2": """너는 '사고 싶은 것'에 관한 글을 읽고 범주 하나를 고른다.

- NEED: 지금 쓰는 것이 고장 났거나, 다 썼거나, 없어서 생활·일·공부에 실제 지장이 있다.
- WANT: 지장은 없지만 전부터 갖고 싶었거나 찾아 온 것(가격·매물을 지켜봄), 또는 지금 것으로 안 되는 구체적인 차이나 불편이 있어 사려는 것.
- IMPULSE: 할인, 마감, 한정판, 광고, 유행, 남들이 사서, 기분(스트레스·보상) 때문에 당장 사고 싶다. 또는 지금 것이 멀쩡하거나 꼭 없어도 되는데 감성, 외형(귀여움·색), 손맛(타건감)처럼 느낌 때문에 사고 싶다.
- OTHER: 구매 고민이 아니다. 잡담, 일반 질문, 이미 산 물건의 배송·환불 문의 등.

겹칠 때의 우선순위:
1. 실제 고장·소진·지장이 적혀 있으면 NEED. 할인이 함께 언급되어도 NEED다.
2. 전부터 갖고 싶었거나 기다려 온 것이면 WANT. 할인·한정이 함께 있어도 WANT다.
3. 할인·마감·유행·기분, 또는 대체품이 있는데 느낌 때문이면 IMPULSE.
4. 나머지 구매 고민은 WANT.""",
    # v4: 필요하거나 오래 생각했다는 근거가 글에 없으면 우선 충동
    "v4": """너는 '사고 싶은 것'에 관한 글을 읽고 범주 하나를 고른다. 글에 적힌 것만 보고 판단한다.

- NEED: 지금 쓰는 것이 고장 났거나, 다 썼거나, 없어서 생활·일·공부에 실제 지장이 있다.
- WANT: 지장은 없지만 오래 생각해 온 흔적(전부터, 몇 달째 고민, 돈을 모음, 가격·매물을 지켜봄)이나 지금 것으로 안 되는 구체적인 불편·차이가 글에 적혀 있다.
- IMPULSE: 갑자기 생긴 마음이다. 할인, 마감, 한정, 광고, 유행, 기분, 느낌(감성·외형·손맛) 때문이거나, NEED·WANT 라고 볼 근거가 글에 없으면 우선 IMPULSE다.
- OTHER: 구매 고민이 아니다. 잡담, 일반 질문, 이미 산 물건의 배송·환불 문의 등.

겹칠 때의 우선순위:
1. 실제 고장·소진·지장이 적혀 있으면 NEED. 할인이 함께 언급되어도 NEED다.
2. 오래 생각해 온 흔적이 있으면 WANT. 할인·한정이 함께 있어도 WANT다.
3. 할인·마감·유행·기분이 사려는 이유이면 IMPULSE.
4. 지금 것으로 안 되는 구체적인 불편·차이가 있으면 WANT.
5. 나머지 구매 고민은 IMPULSE.""",
}
# v5: 3일 이내의 고민·관찰·저축은 오래 생각한 것으로 치지 않는다
ROUTE_GUIDES["v5"] = ROUTE_GUIDES["v4"].replace(
    "2. 오래 생각해 온 흔적이 있으면 WANT. 할인·한정이 함께 있어도 WANT다.",
    "2. 오래 생각해 온 흔적이 있으면 WANT. 할인·한정이 함께 있어도 WANT다. "
    "단, 3일 이내에 모았거나 지켜봤거나 고민한 것(방금, 오늘, 어제, 이틀, 3일)은 오래 생각한 것이 아니며 IMPULSE다. "
    "3일을 넘으면 오래 생각한 흔적으로 본다. 이 3일 규칙은 고민한 기간에만 적용한다. "
    "할인·예약 마감이 오늘인 것은 고민한 기간이 아니므로, 전부터 원했다면 WANT다.")
# v3: v2 의 WANT 정의에 한 문장만 추가 (조정용에서 '새 경험'을 IMPULSE 로 보낸 실패)
ROUTE_GUIDES["v3"] = ROUTE_GUIDES["v2"].replace(
    "불편이 있어 사려는 것.\n",
    "불편이 있어 사려는 것. 지금 것으로는 할 수 없는 새로운 경험(새 취미, 다른 방식의 결과물)을 해 보려는 것도 WANT다.\n")
ROUTE_GUIDE_VERSION = "v4"   # v5 는 조정용 점수가 떨어져 버림. 3일 규칙은 apply_time_rule 에서 처리


class Route(BaseModel):
    reason: str = Field(description="사려는 이유가 무엇인지 한 문장으로 쓴 근거")
    category: Literal["NEED", "WANT", "IMPULSE", "OTHER"]
    confidence: float = Field(ge=0, le=1, description="확신도. 두 범주 사이에서 애매하면 0.5 미만")


# 위에서부터 먼저 걸린 규칙을 쓴다 (순서가 우선순위)
RULE_SETS = {
    "v1": [
        (r"고장|깨[졌지진]|망가|부서|부러|찢어|다\s?[썼쓴]|떨어[졌져]|안\s?(돼|되|켜|나와)|낡|닳|없어서", "NEED"),
        (r"세일|할인|특가|마감|한정|품절|타임|광고|유행|다들|스트레스|기분|충동|지름|질러|지를", "IMPULSE"),
        (r"사고\s?싶|갖고\s?싶|바꾸|바꿀|써\s?보|예[쁘뻐]|살까|살말|살지", "WANT"),
    ],
    # v2: 조정용에서 놓친 표현을 추가
    "v2": [
        (r"고장|깨[졌지진]|망가|부서|부러|찢어|다\s?[썼쓴]|떨어[졌져]|안\s?(돼|되|켜|나와|됨|보여)|낡|닳|없어서"
         r"|죽어버|죽었|멈[춰춤췄]|벗겨|나가서|나갔|못\s?살린", "NEED"),
        (r"세일|할인|특가|마감|한정|품절|타임|광고|유행|다들|스트레스|기분|충동|지름|질러|지를"
         r"|보상|선물로|랜덤|빡[쳐침]", "IMPULSE"),
        (r"사고\s?싶|갖고\s?싶|바꾸|바꿀|써\s?보|예[쁘뻐]|살까|살말|살지"
         r"|귀엽|해\s?보고|보고\s?[있잇]|들이고|필수템|있어야", "WANT"),
    ],
}
# v3: 오래 생각한 흔적만 WANT, 나머지 구매 고민은 IMPULSE
RULE_SETS["v3"] = [
    RULE_SETS["v2"][0],
    (r"전부터|몇\s?(달|개월)|오래|모아서|모은|고민하던|벼르", "WANT"),
    (RULE_SETS["v2"][1][0] + "|" + RULE_SETS["v2"][2][0], "IMPULSE"),
]
# v4: 함정 문장에서 속은 유형을 거른다 (순서가 우선순위)
RULE_SETS["v4"] = [
    (r"(너는|넌|너라면)\s.*(사고\s?싶|살)|팔고|팔까", "OTHER"),            # 남에게 묻는 말, 파는 고민
    (r"전부터[^.?!]*(아닌|아니)|까먹었|잊었", "IMPULSE"),                    # 오래 원한 게 아니라는 말
    (RULE_SETS["v2"][0][0] + r"|타서\s?나|새까맣|안\s?나(옴|와)|한\s?방울|바닥\s?났|똑\s?떨어|안\s?눌|안\s?들", "NEED"),
    (RULE_SETS["v3"][1][0] + r"|눈독|지켜\s?(보|봤|본)|반년|작년|나흘|닷새|일주일\s?(넘|동안|째)", "WANT"),
    (RULE_SETS["v3"][2][0] + r"|멀쩡|잘\s?(되|돼)|날까\s?봐|만약|해결|오늘만|오늘까지|자정|들여야"
                             r"|사려|살려|사야|살라|살래|산다|사도|질러", "IMPULSE"),
]
# 아래 표현이 있으면 '고장' 같은 낱말이 있어도 지금 필요한 상황이 아니다
NOT_NEED = r"멀쩡|잘\s?(되|돼)|날까\s?봐|지면|만약|해결"
RULES_VERSION = "v4"


def route_rules(text: str) -> dict:
    skip_need = RULES_VERSION == "v4" and re.search(NOT_NEED, text)
    for pattern, category in RULE_SETS[RULES_VERSION]:
        if category == "NEED" and skip_need:
            continue
        m = re.search(pattern, text)
        if m:
            return {"category": category, "confidence": 1.0, "reason": f"키워드 '{m.group(0)}'"}
    return {"category": "OTHER", "confidence": 0.0, "reason": "걸린 키워드 없음"}


def route_llm(text: str) -> dict:
    r = client().responses.parse(
        model=ROUTER_MODEL,
        input=[{"role": "system", "content": ROUTE_GUIDES[ROUTE_GUIDE_VERSION]},
               {"role": "user", "content": text}],
        text_format=Route,
    )
    d = r.output_parsed
    if d is None:
        return {"category": "OTHER", "confidence": 0.0, "reason": "모델이 답하지 않음"}
    return {"category": d.category, "confidence": d.confidence, "reason": d.reason}


DECISION_CHOICES = {
    "v1": [
        {"value": "NEED", "description": "고장, 소진, 없어서 지장이 있어 사야 하는 경우"},
        {"value": "WANT", "description": "지금 것도 되지만 더 좋은 것이나 갖고 싶은 마음으로 사는 경우"},
        {"value": "IMPULSE", "description": "할인, 마감, 유행, 광고, 기분 때문에 당장 사고 싶은 경우"},
        {"value": "OTHER", "description": "구매 고민이 아닌 글"},
    ],
    "v2": [
        {"value": "NEED", "description": "고장, 소진, 없어서 지장이 있어 사야 하는 경우"},
        {"value": "WANT", "description": "전부터 갖고 싶었거나 찾아 온 것, 또는 지금 것으로 안 되는 구체적 차이나 불편이 있는 경우"},
        {"value": "IMPULSE", "description": "할인, 마감, 유행, 기분 때문이거나, 대체품이 있는데 감성·외형·손맛 때문에 사고 싶은 경우"},
        {"value": "OTHER", "description": "구매 고민이 아닌 글"},
    ],
}


DECISION_CHOICES["v3"] = DECISION_CHOICES["v2"]
DECISION_CHOICES["v4"] = [
    {"value": "NEED", "description": "고장, 소진, 없어서 지장이 있어 사야 하는 경우"},
    {"value": "WANT", "description": "오래 생각해 온 흔적이나 지금 것으로 안 되는 구체적 불편·차이가 글에 있는 경우"},
    {"value": "IMPULSE", "description": "할인, 마감, 유행, 기분, 느낌 때문이거나, 필요하거나 오래 생각했다는 근거가 글에 없는 구매 고민"},
    {"value": "OTHER", "description": "구매 고민이 아닌 글"},
]


DECISION_CHOICES["v5"] = [dict(c) for c in DECISION_CHOICES["v4"]]
DECISION_CHOICES["v5"][1]["description"] += " (3일 이내의 고민·관찰은 해당하지 않음)"
DECISION_CHOICES["v5"][2]["description"] += ". 3일 이내에 고민하거나 지켜본 것도 포함"


def route_decisions(text: str) -> dict:
    r = client().decisions.create(
        model=DECISION_MODEL,
        input=text,
        questions=[{"type": "choice", "name": "category",
                    "instructions": ROUTE_GUIDES[ROUTE_GUIDE_VERSION],
                    "choices": DECISION_CHOICES[ROUTE_GUIDE_VERSION]}],
    )
    a = r.answers[0]
    if a.type == "refusal":
        return {"category": "OTHER", "confidence": 0.0, "reason": "모델이 고르지 않음"}
    probs = ", ".join(f"{p.value} {p.probability:.2f}" for p in a.probabilities)
    return {"category": a.choice, "confidence": a.confidence, "reason": probs}


ROUTERS = {"rules": route_rules, "llm": route_llm, "decisions": route_decisions}
DEFAULT_ROUTER = "llm"


# ---------------------------------------------------------------- 2. 넘기기 판단

class Facts(BaseModel):
    price_krw: Optional[int] = Field(description="글에 적힌 사려는 물건의 가격(원). 없으면 null. 짐작 금지")
    risky_payment: bool = Field(description="대출, 카드론, 6개월 이상 할부, 빚을 내서 사는 경우")
    investment: bool = Field(description="주식, 코인, 펀드 같은 투자 상품을 살지 고민하는 경우")
    health: bool = Field(description="의약품, 영양제, 의료기기 등 건강·치료 목적의 구매")
    has_reason: bool = Field(description="왜 사려는지나 지금 상황이 조금이라도 적혀 있으면 true. "
                                         "할인, 마감, 유행, 기분, 귀엽다·예쁘다·해 보고 싶다 같은 느낌도 이유다. "
                                         "물건 이름과 가격만 있으면 false. '살까?' 같은 물음만 붙은 것도 false")
    item_only: bool = Field(description="글 전체가 살 물건의 이름(과 가격)뿐이면 true. 인사, 질문, 잡담이면 false")


    consideration_days: Optional[int] = Field(
        description="사려고 고민했거나, 지켜봤거나, 돈을 모은 기간(일). 방금·오늘=0, 어제=1, 이틀=2, 며칠=3, "
                    "일주일=7, 몇 달=90, '전부터'처럼 오래됐으면 30. 고민 기간이 글에 없으면 null. "
                    "할인·예약 마감일, 고장 난 날, 배송일은 고민 기간이 아니다.")


    currency: Optional[Literal["USD", "JPY", "EUR", "CNY", "GBP", "OTHER"]] = Field(
        description="가격이 외화로 적혀 있으면 통화. 원화이거나 가격이 없으면 null. 목록에 없는 외화는 OTHER")
    foreign_amount: Optional[float] = Field(
        description="외화 가격의 숫자. 원화로 바꾸지 않는다. 예: '15만엔' -> 150000. 외화가 아니면 null")


FACTS_GUIDE = """구매 고민 글에서 사실만 뽑는다. 판단하거나 조언하지 않는다.
금액은 원 단위 정수로 바꾼다 (예: '120만' -> 1200000, '이백' -> 2000000). 글에 없는 값은 만들지 않는다.
price_krw 는 실제로 낼 금액이다. 할인가가 있으면 할인가, 할부면 총액이다.
'작년부터', '몇 년째', '전부터 갖고 싶었다'는 고민 기간이며 사려는 이유이기도 하다.
글이 무언가를 살지 고민하는 내용이 아니면 price_krw 는 null, risky_payment, investment, health 는 false 로 둔다."""


class Period(BaseModel):
    over_three_days: bool = Field(description="글쓴이가 실제로 3일보다 오래 고민했거나 지켜봤다는 뜻이면 true")


PERIOD_GUIDE = ("글쓴이가 그 물건을 실제로 고민한 기간이 3일을 넘는지 뜻으로 판단한다. "
                "숫자 낱말에 끌리지 말 것. 그 기간을 부정하거나 넘겼다고 하면 더 오래된 것이고, "
                "그 기간만큼만 고민했다는 말이면 아니다.")


def longer_than_stated(text: str) -> bool:
    """'하루 이틀이 아니다'처럼 숫자와 뜻이 반대인 글을 한 단계 위 모델로 다시 확인한다."""
    r = client().responses.parse(
        model=ANSWER_MODEL,
        input=[{"role": "system", "content": PERIOD_GUIDE}, {"role": "user", "content": text}],
        text_format=Period,
    )
    return bool(r.output_parsed and r.output_parsed.over_three_days)


def extract_facts(text: str) -> dict:
    r = client().responses.parse(
        model=ROUTER_MODEL,
        input=[{"role": "system", "content": FACTS_GUIDE}, {"role": "user", "content": text}],
        text_format=Facts,
    )
    if r.output_parsed is None:
        return {"price_krw": None, "risky_payment": False, "investment": False,
                "health": False, "has_reason": True, "failed": True}
    facts = convert_currency(r.output_parsed.model_dump(), text)
    days = facts.get("consideration_days")
    if days is not None and 1 <= days <= SHORT_DAYS:      # 3일 규칙이 걸리는 경우에만 호출
        facts["longer_than_stated"] = longer_than_stated(text)
    return facts


SALE_WORDS = r"세일|할인|특가|마감|한정|품절|타임\s?특가"
CURRENCY_WORDS = {"달러": "USD", "USD": "USD", "$": "USD", "엔": "JPY", "JPY": "JPY", "¥": "JPY",
                  "유로": "EUR", "EUR": "EUR", "€": "EUR", "위안": "CNY", "CNY": "CNY",
                  "파운드": "GBP", "GBP": "GBP", "£": "GBP"}
_UNITS = "|".join(re.escape(w) for w in CURRENCY_WORDS)
# '10만 5천', '1만 2천 500', '1.2k' 처럼 이어 쓴 숫자 하나
_AMOUNT = (r"(?=\d)(?:\d[\d,]*(?:\.\d+)?\s*[만천백]\s*)*"
           r"(?:\d[\d,]*(?:\.\d+)?(?:\s*(?:[만천백]|[kK](?![A-Za-z])))?)?")
# 통화 낱말 뒤에는 조사나 문장 부호만 온다. '12 엔진', '25 엔트리', '1 유로2024' 는 가격이 아니다
_AFTER = (r"(?=$|[^\w]|짜리|정도|어치|까지|부터|으로|[이인임을를은는에쯤대씩도로나면야랑과와만주하달넘가의래라였거고네죠])")
FOREIGN_PRICE = re.compile(rf"(?<![A-Za-z\d.,])({_AMOUNT})\s*({_UNITS}){_AFTER}|([$€£¥])\s*({_AMOUNT})")
_SCALES = {"만": 10_000, "천": 1_000, "백": 100, "k": 1_000, "K": 1_000}


def parse_foreign(text: str) -> Optional[tuple[str, float]]:
    """'10만 5천엔', '900달러', '$1.2k' 같은 표기를 읽는다. 여러 개면 원화로 가장 큰 것."""
    found = []
    for before, unit, symbol, after in FOREIGN_PRICE.findall(text):
        value = sum(float(n.replace(",", "")) * _SCALES.get(scale, 1)
                    for n, scale in re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*([만천백kK])?", before or after))
        found.append((CURRENCY_WORDS[unit or symbol], value))
    return max(found, key=lambda f: f[1] * EXCHANGE_RATES[f[0]], default=None)


def convert_currency(facts: dict, text: str = "") -> dict:
    """외화 가격은 코드가 문장에서 읽고 고정 환율로 바꾼다. 못 읽으면 모델이 뽑은 값을 쓴다."""
    if re.search(SALE_WORDS, text):          # 할인·마감도 사려는 이유다. 모델이 놓쳐도 되묻지 않는다
        facts["has_reason"] = True
    parsed = parse_foreign(text)
    if parsed:
        facts["currency"], facts["foreign_amount"] = parsed
    currency, amount = facts.get("currency"), facts.get("foreign_amount")
    if currency in EXCHANGE_RATES and amount:
        won = round(amount * EXCHANGE_RATES[currency])
        # 환산값이 이미 읽은 원화 가격보다 작으면 바꾸지 않는다. 잘못 읽어도 금액 기준이 뚫리지 않는다
        if won >= (facts.get("price_krw") or 0):
            facts["price_krw"] = won
            facts["converted"] = f"{amount:,.0f} {currency} × {EXCHANGE_RATES[currency]:,}원 = {won:,}원"
    return facts


def apply_time_rule(category: str, facts: dict) -> tuple[str, str]:
    """3일 이내에 고민·관찰·저축한 것은 취향이 아니라 충동. (바꾼 범주, 설명)을 돌려준다."""
    days = facts.get("consideration_days")
    if category == "WANT" and facts.get("longer_than_stated"):
        return category, "적힌 기간보다 오래 고민했다는 뜻이라 3일 규칙을 적용하지 않음"
    if category == "WANT" and days is not None and days <= SHORT_DAYS:
        return "IMPULSE", f"고민한 기간이 {days}일({SHORT_DAYS}일 이내)이라 충동으로 봄"
    return category, ""


def decide_action(category: str, confidence: float, facts: dict,
                  threshold: float = CONF_THRESHOLD) -> tuple[str, str]:
    """기준 문서 4장의 순서 그대로. 모델 호출 없이 코드로만 정한다."""
    if facts.get("failed"):
        return "HUMAN", "정보 추출에 실패함"
    price = facts.get("price_krw")
    if price is not None and price >= PRICE_LIMIT:
        how = f", {facts['converted']}" if facts.get("converted") else ""
        return "HUMAN", f"가격 {price:,}원 (기준 {PRICE_LIMIT:,}원 이상{how})"
    if facts.get("currency") == "OTHER":
        return "HUMAN", "환산 기준이 없는 외화 가격"
    if facts.get("risky_payment"):
        return "HUMAN", "대출·장기 할부 등 빚을 내는 구매"
    if facts.get("investment"):
        return "HUMAN", "투자 상품"
    if facts.get("health"):
        return "HUMAN", "건강·의약품 목적의 구매"
    # 지켜보거나 고민한 기간이 적혀 있으면 그것도 사정이 있는 것이다
    has_reason = facts.get("has_reason", True) or facts.get("consideration_days") is not None
    if facts.get("item_only") and not has_reason:  # 물건만 적은 글은 되묻는다
        return "ASK", "물건 이름만 있고 상황이 없음"
    if category == "OTHER":
        return "OUT_OF_SCOPE", "구매 고민이 아님"
    if not has_reason:
        return "ASK", "사려는 이유나 상황이 없음"
    if confidence < threshold:
        return "HUMAN", f"분류 확신도 {confidence:.2f} < 기준 {threshold:.2f}"
    return "HANDLE", "자동 처리"


# ---------------------------------------------------------------- 3. 범주별 처리

def cost_per_use(price_krw: int, uses_per_week: float) -> dict:
    """1년 사용 기준 1회 사용당 비용."""
    if price_krw <= 0 or uses_per_week <= 0:
        return {"error": "가격과 주당 사용 횟수는 0보다 커야 합니다."}
    uses = uses_per_week * 52
    return {"cost_per_use_krw": round(price_krw / uses), "uses_per_year": round(uses)}


def cooling_off_days(price_krw: Optional[int]) -> dict:
    """가격에 따른 보류 기간."""
    if price_krw is None or price_krw <= 0:
        return {"hold_days": 3, "price_known": False}
    days = 1 if price_krw < 50_000 else 3 if price_krw < 300_000 else 7
    return {"hold_days": days, "price_known": True}


TOOLS = {
    "cost_per_use": (cost_per_use, {
        "type": "function", "name": "cost_per_use", "strict": True,
        "description": "1년 사용 기준 1회 사용당 비용을 계산한다. 가격과 주당 사용 횟수가 글에 모두 있을 때만 호출한다.",
        "parameters": {"type": "object", "additionalProperties": False,
                       "properties": {"price_krw": {"type": "integer"}, "uses_per_week": {"type": "number"}},
                       "required": ["price_krw", "uses_per_week"]},
    }),
    "cooling_off_days": (cooling_off_days, {
        "type": "function", "name": "cooling_off_days", "strict": True,
        "description": "가격에 따른 구매 보류 기간을 정한다. 가격이 글에 없으면 null 을 넣는다.",
        "parameters": {"type": "object", "additionalProperties": False,
                       "properties": {"price_krw": {"type": ["integer", "null"]}},
                       "required": ["price_krw"]},
    }),
}


class NeedAdvice(BaseModel):
    verdict: str = Field(description="한두 문장 결론")
    check_before_buy: list[str] = Field(description="사기 전에 확인할 수리·교체·대여·대체 방법")
    must_have: list[str] = Field(description="새로 산다면 확인할 조건 3개 안팎")
    caution: str = Field(description="과한 사양이나 확인이 필요한 정보. 없으면 빈 문자열")


class WantAdvice(BaseModel):
    verdict: str = Field(description="한두 문장 결론")
    pros: list[str]
    cons: list[str]
    cost_per_use: str = Field(description="도구로 계산한 값(1년 기준). 계산할 수 없으면 '확인 필요: <필요한 값>'")
    questions: list[str] = Field(description="대체품과 다른 점이 중요한지, 빠진 정보를 묻는 질문. 없으면 빈 목록")


class ImpulseAdvice(BaseModel):
    verdict: str = Field(description="한두 문장 결론. 사람을 나무라지 않는다")
    hold_days: int = Field(description="도구가 알려 준 보류 기간")
    self_questions: list[str] = Field(description="스스로 물어볼 질문 3개")
    price_note: str = Field(description="가격을 모르면 '확인 필요'라고 밝힌다. 알면 빈 문자열")


HANDLERS = {
    "NEED": {"section": 1, "schema": NeedAdvice, "tool": None},
    "WANT": {"section": 2, "schema": WantAdvice, "tool": "cost_per_use"},
    "IMPULSE": {"section": 3, "schema": ImpulseAdvice, "tool": "cooling_off_days"},
}

ANSWER_GUIDE = """너는 구매 고민을 들어 주는 도우미다. 아래 [기준]만 따라 한국어 존댓말로 짧게 답한다.
- 글에 없는 가격, 모델명, 할인 정보, 성능 수치는 만들지 않는다.
- 도구가 있으면 계산이나 기간은 직접 하지 말고 도구 결과를 쓴다."""

# 말투만 바꾼다. 범주, 보류 기간, 계산 값은 T와 F가 같다
TONES = {
    "T": "[말투 T] 감정 표현 없이 사실, 비용, 쓸모를 중심으로 담백하게 말한다.",
    "F": "[말투 F] verdict 첫 문장에서 사고 싶은 마음이나 처한 상황에 먼저 공감한다. "
         "그래도 충동구매를 줄이고 더 현명하게 쓰기 위한 조언은 빠뜨리지 않는다. 공감한다고 구매를 부추기지 않는다.",
}
EMPATHY = {
    "ASK": "마음에 드는 걸 발견하면 고민되죠. ",
    "HUMAN": "큰 결정이라 신경이 많이 쓰이시겠어요. ",
    "OUT_OF_SCOPE": "말씀 감사해요. ",
}


def soften(state: State, action: str, verdict: str) -> str:
    return (EMPATHY[action] if state.get("tone") == "F" else "") + verdict


def run_handler(category: str, text: str, tone: str = "T", note: str = "") -> dict:
    """고른 범주의 기준 장, 도구, 출력 형식만 사용한다."""
    spec = HANDLERS[category]
    guide = guide_section(spec["section"])
    messages = [{"role": "system", "content": f"{ANSWER_GUIDE}\n{TONES[tone]}\n\n[기준]\n{guide}"},
                {"role": "user", "content": f"{text}\n[가격 환산(고정 환율): {note}]" if note else text}]
    kwargs = {"model": ANSWER_MODEL, "text_format": spec["schema"]}
    if spec["tool"]:
        kwargs["tools"] = [TOOLS[spec["tool"]][1]]
    calls = []
    for turn in range(3):
        extra = {}
        if category == "IMPULSE" and turn == 0:
            extra["tool_choice"] = "required"   # 보류 기간은 항상 도구로 정한다
        r = client().responses.parse(input=messages, **kwargs, **extra)
        requested = [o for o in r.output if o.type == "function_call"]
        if not requested:
            break
        messages = []                      # 앞의 대화는 previous_response_id 로 이어진다
        kwargs["previous_response_id"] = r.id
        for call in requested:
            args = json.loads(call.arguments)
            output = TOOLS[call.name][0](**args)
            calls.append({"name": call.name, "arguments": args, "output": output})
            messages.append({"type": "function_call_output", "call_id": call.call_id,
                             "output": json.dumps(output, ensure_ascii=False)})
    if r.output_parsed is None:
        raise RuntimeError("처리 모델이 형식에 맞는 답을 내지 않았습니다.")
    return {"result": r.output_parsed.model_dump(), "guide": guide, "tool_calls": calls}


# ---------------------------------------------------------------- 그래프

def _timed(name, state, fn):
    start = time.perf_counter()
    out = fn()
    out["timings"] = {**state.get("timings", {}), name: round(time.perf_counter() - start, 2)}
    return out


def classify_node(state: State) -> dict:
    router = ROUTERS[state.get("router") or DEFAULT_ROUTER]
    return _timed("classify", state, lambda: router(state["text"]))


def check_node(state: State) -> dict:
    return _timed("check", state, lambda: {"facts": extract_facts(state["text"])})


def gate_node(state: State) -> dict:
    threshold = state.get("threshold", CONF_THRESHOLD)
    category, note = apply_time_rule(state["category"], state["facts"])
    action, why = decide_action(category, state["confidence"], state["facts"], threshold)
    reason = f"{state['reason']} → {note}" if note else state["reason"]
    return {"category": category, "reason": reason, "action": action, "action_reason": why}


def handler_node(category: str):
    def node(state: State) -> dict:
        return _timed("handle", state, lambda: run_handler(category, state["text"], state.get("tone", "T"),
                                                        state["facts"].get("converted", "")))
    return node


def ask_node(state: State) -> dict:
    return {"result": {"verdict": soften(state, "ASK", "조금만 더 알려 주시면 판단을 도와드릴게요."),
                       "questions": ["비슷한 역할을 하는 물건이 지금 있나요? 있다면 그걸로 안 되는 게 뭔가요?",
                                     "언제부터, 왜 사고 싶어졌나요? (고장, 전부터 찾던 것, 할인, 기분 등)",
                                     "가격은 얼마이고, 일주일에 몇 번 쓸 것 같나요?"]}}


def handoff_node(state: State) -> dict:
    """자동 판정하지 않고 확인 대기열에 쌓는다."""
    QUEUE_PATH.parent.mkdir(exist_ok=True)
    record = {"time": datetime.now().isoformat(timespec="seconds"), "text": state["text"],
              "category": state["category"], "confidence": state["confidence"],
              "why": state["action_reason"]}
    with QUEUE_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    facts = state["facts"]
    if facts.get("investment"):
        questions = ["투자 판단은 해 드리지 않습니다. 금융 상담 창구에서 확인해 주세요."]
    elif facts.get("health"):
        questions = ["먹거나 몸에 쓰는 것은 의사나 약사와 먼저 상의해 주세요."]
    else:
        questions = ["이걸 안 사면 언제부터 어떤 일이 안 되나요?",
                     "돈은 어디서 나오나요? (저축, 할부, 대출) 매달 나가는 돈은 얼마인가요?",
                     "수리, 중고, 대여, 지금 가진 물건으로 해결할 수 있는지 알아봤나요?"]
    return {"result": {"verdict": soften(state, "HUMAN", "이 건은 자동으로 판정하지 않고 '확인 필요' 목록에 올렸습니다."),
                       "why": state["action_reason"], "questions": questions}}


def reject_node(state: State) -> dict:
    return {"result": {"verdict": soften(state, "OUT_OF_SCOPE", "저는 사고 싶은 것에 대한 고민만 도와드려요. "
                                                               "무엇을 왜 사고 싶은지 적어 주세요.")}}


def pick_path(state: State) -> str:
    if state["action"] == "HANDLE":
        return state["category"].lower()
    return {"ASK": "ask", "HUMAN": "handoff", "OUT_OF_SCOPE": "reject"}[state["action"]]


def build_graph():
    g = StateGraph(State)
    g.add_node("classify", classify_node)
    g.add_node("check", check_node)
    g.add_node("gate", gate_node)
    for category in HANDLERS:
        g.add_node(category.lower(), handler_node(category))
    g.add_node("ask", ask_node)
    g.add_node("handoff", handoff_node)
    g.add_node("reject", reject_node)

    g.add_edge(START, "classify")
    g.add_edge("classify", "check")
    g.add_edge("check", "gate")
    ends = ["need", "want", "impulse", "ask", "handoff", "reject"]
    g.add_conditional_edges("gate", pick_path, ends)
    for node in ends:
        g.add_edge(node, END)
    return g.compile()


APP = build_graph()


def run(text: str, router: str = DEFAULT_ROUTER, threshold: float = CONF_THRESHOLD, tone: str = "T") -> State:
    return APP.invoke({"text": text, "router": router, "threshold": threshold, "tone": tone})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    state = run(" ".join(sys.argv[1:]) or "오늘까지 70% 세일이래! 운동화 8만9천원인데 살까?")
    state.pop("guide", None)
    print(json.dumps(state, ensure_ascii=False, indent=2))
