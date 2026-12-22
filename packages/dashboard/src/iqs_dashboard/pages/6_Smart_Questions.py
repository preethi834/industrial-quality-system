"""Smart questions (step 8a): the next question with the highest expected information gain.

The Bayesian-network ranking is separate from the conformal cause set. It only knows the
causes it was fitted on, so the case's novelty warning is shown next to it, always.
"""

from __future__ import annotations

import streamlit as st

from iqs_dashboard import loop_client as api
from iqs_dashboard.capabilities import available

st.set_page_config(page_title="Smart questions", layout="wide")
st.title("Smart questions")
st.caption(
    "Bayesian network over symptoms: asks the question that is expected to narrow the "
    "causes most, until the top cause reaches τ. Fitted and evaluated on simulator data only."
)

try:
    c = api.get_loop_client()
    dcaps = c.diagnosis_capabilities()
except api.LoopAPIError as exc:
    st.error(f"{exc.service} API error {exc.status}: {exc.detail}")
    st.stop()
except Exception as exc:  # noqa: BLE001  (connection errors: show, do not crash)
    st.error(f"API not reachable: {type(exc).__name__}")
    st.stop()

if not (available(st, dcaps, "cases") and available(st, dcaps, "smart_questions")):
    st.stop()

cases = [x for x in c.cases() if x["phase"] != "not_started"]
if not cases:
    st.write("No case has been run yet.")
    st.stop()
labels = {f"{x['title']} · {x['phase']}": x for x in cases}
case = labels[st.selectbox("Case", list(labels), key="sq_case")]
try:
    s = c.next_question(case["case_id"])
except api.LoopAPIError as exc:
    st.info(f"No question session for this case ({exc.detail}).")
    st.stop()

left, right = st.columns(2)
with left:
    st.subheader("Bayesian-network ranking")
    # Novelty warning next to the ranking, whatever the status (a confident ranking can
    # still be wrong for a new problem).
    if s["novel"]:
        st.warning(s["novelty_warning"])
    st.dataframe(
        [
            {"cause": r["cause_code"], "probability": round(r["probability"], 3)}
            for r in s["ranking"]
        ],
        hide_index=True,
    )
    st.caption(s["scope_note"])

with right:
    st.subheader("Next question")
    st.write(f"Asked {s['n_asked']}, open {s['n_open']}, τ = {s['tau']:.2f}")
    if s["status"] == "confident":
        st.success(
            f"Top cause reached τ: {s['top_cause']} ({s['top_probability']:.2f}). "
            "No further question suggested; confirm the cause on the case."
        )
    elif s["status"] == "exhausted":
        st.info("All questions answered without reaching τ.")
    else:
        q = s["next_question"]
        st.markdown(f"**{q['text_en']}**")
        kind = "data check" if q["kind"] == "data_check" else "engineer"
        st.caption(f"{q['code']} · {kind} · expected information gain {q['eig_bits']:.2f} bit")
        if case["phase"] == "awaiting_confirmation":
            yes, no = st.columns(2)
            answer = None
            if yes.button("Yes", key="sq_yes"):
                answer = True
            if no.button("No", key="sq_no"):
                answer = False
            if answer is not None:
                c.answer(case["case_id"], q["code"], answer)
                st.rerun()
    if s["answers"]:
        st.write(
            "Answers:",
            ", ".join(f"{a['code']} = {'yes' if a['answer'] else 'no'}" for a in s["answers"]),
        )
