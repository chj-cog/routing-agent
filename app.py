"""데모 화면:  streamlit run app.py"""
import json

import streamlit as st

import agent

st.set_page_config(page_title="살까 말까 판별기", page_icon="🛒", layout="centered")

BADGES = {
    "HANDLE": ("success", "자동 처리"),
    "ASK": ("info", "되묻기 · 정보가 더 필요해요"),
    "HUMAN": ("error", "사람 확인 · 자동 판정하지 않았어요"),
    "OUT_OF_SCOPE": ("warning", "범위 밖 · 처리하지 않았어요"),
}
LABELS = {
    "check_before_buy": "사기 전에 확인", "must_have": "산다면 확인할 조건", "caution": "주의",
    "pros": "좋은 점", "cons": "걸리는 점", "cost_per_use": "1회 사용당 비용", "questions": "알려 주세요",
    "hold_days": "보류 기간(일)", "self_questions": "스스로 물어보기", "price_note": "가격", "why": "넘긴 이유",
}
EXAMPLES = {
    "필요": "노트북 배터리가 30분밖에 안 가서 수업 때 못 써. 새로 살까?",
    "취향": "전부터 갖고 싶던 기계식 키보드야. 지금 것보다 손목이 편할 것 같아. 12만원이고 일주일에 5번 쓸 듯",
    "충동": "오늘까지 70% 세일이래!! 운동화 8만9천원인데 살까",
    "되묻기": "에어팟 살까?",
    "사람 확인": "150만원짜리 카메라 12개월 할부로 살까 해",
    "범위 밖": "오늘 저녁 뭐 먹지",
}

st.title("🛒 살까 말까 판별기")
st.caption("사고 싶은 것과 이유를 적어 주세요. 필요 / 취향·업그레이드 / 충동으로 나눠 다르게 도와드립니다.")

tone = st.radio("답하는 방식", ["T", "F"], horizontal=True,
                format_func={"T": "T 모드 · 사실과 비용 중심", "F": "F 모드 · 공감 먼저"}.get)

with st.sidebar:
    router = st.selectbox("라우터", list(agent.ROUTERS), index=list(agent.ROUTERS).index(agent.DEFAULT_ROUTER))
    threshold = st.slider("사람에게 넘기는 확신도 기준", 0.0, 1.0, agent.CONF_THRESHOLD, 0.05)
    queue_box = st.container()

st.write("예시")
for column, (name, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    if column.button(name, use_container_width=True):
        st.session_state["text"] = example

text = st.text_area("고민 적기", key="text", placeholder="예: 헤드폰 갖고 싶은데 25만원이야")

if st.button("판별하기", type="primary") and text.strip():
    try:
        with st.spinner("판별하는 중..."):
            st.session_state["state"] = agent.run(text.strip(), router=router, threshold=threshold, tone=tone)
    except Exception as e:  # 화면에서 원인을 바로 보이게 한다
        st.session_state.pop("state", None)
        st.error(f"실행하지 못했습니다: {e}")

with queue_box:
    st.subheader("확인 필요 목록")
    if agent.QUEUE_PATH.exists():
        for line in reversed(agent.QUEUE_PATH.read_text(encoding="utf-8").splitlines()[-10:]):
            item = json.loads(line)
            st.markdown(f"**{item['why']}**  \n{item['text']}")
    else:
        st.caption("아직 없습니다.")

state = st.session_state.get("state")
if state:
    st.caption(f"입력: {state['text']}")
    kind, label = BADGES[state["action"]]
    why = "" if state["action"] == "HANDLE" else f" — {state['action_reason']}"
    getattr(st, kind)(f"**{label}**{why}")

    c1, c2, c3 = st.columns(3)
    c1.metric("고른 범주", agent.CATEGORY_NAMES[state["category"]])
    c2.metric("확신도", f"{state['confidence']:.2f}")
    c3.metric("넘기기", "예" if state["action"] == "HUMAN" else "아니오")
    st.caption(f"분류 근거: {state['reason']}")

    result = state["result"]
    st.markdown(f"#### {result['verdict']}")
    for key, value in result.items():
        if key == "verdict" or value in ("", [], None):
            continue
        st.markdown(f"**{LABELS.get(key, key)}**")
        if isinstance(value, list):
            st.markdown("\n".join(f"- {v}" for v in value))
        else:
            st.write(f"{value}일" if key == "hold_days" else value)

    with st.expander("처리에 쓴 근거 (뽑은 사실 · 도구 · 기준 문서 · 걸린 시간)"):
        st.json({"facts": state["facts"], "tool_calls": state.get("tool_calls", []),
                 "timings": state.get("timings", {})})
        if state.get("guide"):
            st.markdown(state["guide"])
        else:
            st.caption("자동 처리하지 않아 기준 문서를 모델에 넣지 않았습니다.")
