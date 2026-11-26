"""
Bridge Inspection Challenge (Machine Learning and Data Analysis 2026/27): leaderboard and submissions
(Streamlit Community Cloud).

    streamlit run streamlit_app.py

The settings (HF_TOKEN, DATASET_REPO, MAX_SUBMISSIONS_PER_DAY, ...) come from the secrets of the app (Settings ->
Secrets on Streamlit Community Cloud, or .streamlit/secrets.toml locally) or from environment variables: see
leaderboard.py. DATASET_URL and BRIEF_URL, optional, are the links of the students' ZIP and of the brief.
"""
import html
import math
import os
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Bridge Inspection Challenge", page_icon="🌉", layout="wide")

# root-level secrets -> environment variables, read by leaderboard.py when it is imported
try:
    for _key, _value in st.secrets.items():
        if isinstance(_value, (str, int, float, bool)):
            os.environ.setdefault(_key, str(_value))
except Exception:  # no secrets file: environment variables or defaults
    pass

import leaderboard as lb  # noqa: E402  (after the secrets)

APP_DIR = Path(__file__).parent
THUMBNAILS_IMAGE = APP_DIR / "assets" / "thumbnails.png"
DATASET_URL = os.environ.get(
    "DATASET_URL",
    "https://huggingface.co/datasets/dionigi95/ml2026-bridge-inspection-challenge/resolve/main/data.zip?download=true",
).strip()
BRIEF_URL = os.environ.get("BRIEF_URL", "").strip()
COURSE = "Machine Learning and Data Analysis · Course challenge 2026/27"


@st.cache_resource(show_spinner="Loading the leaderboard…")
def get_board():
    """One shared state for every visitor: labels, submissions and participants, loaded from the dataset"""
    return lb.Leaderboard()


board = get_board()

# --------------------------------------------------------------------------- style
# colours of the challenge page on the website: blue #1F5F8B -> #3A8DBF, orange #E67E22, cards #F1F6FA / #C8D9E6

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Work+Sans:wght@400;500;600;700&display=swap');
.block-container {max-width: 1220px; padding-top: 2.4rem;}
[data-testid="stMarkdownContainer"] h2 {font-size: 1.45rem; margin-top: 0.8rem; color: #1F5F8B;}
[data-testid="stMarkdownContainer"] h4 {font-size: 1.1rem; color: #1F5F8B;}
h1, h2, h3, h4, .hero, .chip, .badge, .tile-value {font-family: 'Work Sans', sans-serif !important;}
.hero {background: linear-gradient(135deg, #1F5F8B 0%, #3A8DBF 100%);
       border-radius: 16px; padding: 22px 30px 18px; margin-bottom: 14px;}
.hero, .hero * {color: #fff !important;}
.hero h1 {font-size: 2.1rem; font-weight: 700; margin: 2px 0 6px; padding: 0; letter-spacing: -0.5px;}
.hero-course {text-transform: uppercase; letter-spacing: 1.5px; font-size: 0.78rem; opacity: 0.85;}
.hero-tagline {font-size: 1.03rem; opacity: 0.95; max-width: 860px; margin: 0 0 14px; line-height: 1.5;}
.chips {display: flex; flex-wrap: wrap; gap: 8px;}
.chip {background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.32); border-radius: 999px;
       padding: 4px 12px; font-size: 0.86rem; white-space: nowrap;}
.badge {display: inline-block; margin-top: 14px; border-radius: 8px; padding: 5px 12px; font-size: 0.86rem;
        font-weight: 600; background: #1E9E5A;}
.tiles {display: flex; flex-wrap: wrap; gap: 12px; margin: 4px 0 14px;}
.tile {flex: 1 1 130px; background: #F1F6FA; border: 1px solid #C8D9E6; border-radius: 12px; padding: 10px 16px;}
.tile-label {font-size: 0.8rem; color: #5F6678; text-transform: uppercase; letter-spacing: 0.8px;}
.tile-value {font-size: 1.45rem; font-weight: 700; color: #1F5F8B;}
.lb-wrap {max-height: 760px; overflow: auto; border: 1px solid #C8D9E6; border-radius: 12px;}
table.lb {width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.95rem; margin: 0;}
table.lb th {position: sticky; top: 0; z-index: 1; background: #1F5F8B; color: #fff; font-weight: 600;
             text-align: left; padding: 10px 12px; white-space: nowrap; border: none;}
table.lb td {padding: 8px 12px; border: none; border-top: 1px solid #E3ECF3; white-space: nowrap;}
table.lb th.num, table.lb td.num {text-align: right; font-variant-numeric: tabular-nums;}
table.lb td.name {white-space: normal; font-weight: 600; color: #1D2433;}
table.lb td.cost {font-weight: 700; color: #1F5F8B;}
table.lb tr:nth-child(even) td {background: #F7FAFC;}
table.lb tr.ref td {background: #F1F2F4; color: #8A93A6; font-style: italic; font-weight: 400;}
table.lb tr.ref td.cost, table.lb tr.ref td.name {color: #8A93A6; font-weight: 600;}
.lb-note {font-size: 0.85rem; color: #5F6678; margin-top: 6px;}
.card {background: #F1F6FA; border: 1px solid #C8D9E6; border-radius: 12px; padding: 4px 18px 8px;}
.thumbs img {width: 100%; border-radius: 8px; display: block;}
.footer {text-align: center; color: #5F6678; font-size: 0.85rem; margin-top: 28px;}
button[data-testid^="stBaseButton-primary"], a[data-testid="stBaseLinkButton-primary"]
  {background: #E67E22; border-color: #E67E22; color: #fff;}
button[data-testid^="stBaseButton-primary"]:hover, a[data-testid="stBaseLinkButton-primary"]:hover
  {background: #CF6D16; border-color: #CF6D16; color: #fff;}
@media (max-width: 640px) {
  .hero {padding: 18px 18px 14px;}
  .hero h1 {font-size: 1.7rem;}
  .chip {white-space: normal;}
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- header

st.markdown(f"""
<div class="hero">
  <div class="hero-course">{COURSE}</div>
  <h1>{html.escape(lb.TITLE)}</h1>
  <p class="hero-tagline">Which bridge elements should we inspect? For every element photographed in the 2026 drone
  campaign, predict the probability of a severe defect and decide whether to send it to a detailed inspection: you
  are scored on the cost of your decisions.</p>
  <div class="chips">
    <span class="chip">🌉 {board.size:,} test elements · campaign 2026</span>
    <span class="chip">💶 Ranked by cost per element (lower is better)</span>
    <span class="chip">🕒 Your last valid submission counts</span>
    <span class="chip">📤 Up to {lb.MAX_PER_DAY} submissions per day</span>
  </div>
  <span class="badge">● Submissions open · the challenge does not close</span>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- helpers


def fmt(value, pattern, missing="–"):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return missing
    return pattern.format(value)


MEDALS = {1: "🥇", 2: "🥈", 3: "🥉"}


def board_html(table):
    head = ("<tr><th>Rank</th><th>Name</th><th class='num'>Cost (€/element)</th><th class='num'>AUC</th>"
            "<th class='num'>F1</th><th class='num'>Inspected (%)</th><th class='num'>Submissions</th>"
            "<th>Last submission</th></tr>")
    rows = []
    for r in table.itertuples(index=False):
        if r.reference:
            rank, subs, last = "", "", "reference"
        else:
            rank = f"{MEDALS.get(int(r.rank), '')} {int(r.rank)}".strip()
            subs, last = str(int(r.submissions)), f"{r.last:%d %b %Y, %H:%M}"
        rows.append(
            f"<tr class='{'ref' if r.reference else ''}'><td>{rank}</td>"
            f"<td class='name'>{html.escape(r.name)}</td>"
            f"<td class='num cost'>{fmt(r.cost, '€{:,.0f}')}</td>"
            f"<td class='num'>{fmt(r.auc, '{:.3f}')}</td>"
            f"<td class='num'>{fmt(r.f1, '{:.3f}')}</td>"
            f"<td class='num'>{fmt(r.inspected * 100, '{:.1f}')}</td>"
            f"<td class='num'>{subs}</td><td>{last}</td></tr>")
    # a single line: indented HTML would be read as a Markdown code block
    return f"<div class='lb-wrap'><table class='lb'><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table></div>"


def tiles(items):
    return "<div class='tiles'>" + "".join(
        f"<div class='tile'><div class='tile-label'>{k}</div><div class='tile-value'>{v}</div></div>"
        for k, v in items) + "</div>"


def summary_tiles(table, stats):
    people = table[~table["reference"]]
    best = fmt(people["cost"].min(), "€{:,.0f}") if len(people) else "–"
    return tiles([("Participants", f"{stats['participants']:,}"), ("Valid submissions", f"{stats['submissions']:,}"),
                  ("Best cost per element", best), ("Inspect everything", fmt(lb.C_INSP, "€{:,.0f}"))])


# --------------------------------------------------------------------------- texts

ref = {r["name"]: r for r in board.references}
NOTHING_COST = ref["Inspect nothing"]["cost"]

FORMAT_HELP = f"""
#### 📄 File format
A CSV with the header `record_id,p_severe,inspect` and **one row per test record** ({board.size:,} rows, any
order), as in `data/sample_submission.csv`:

```
record_id,p_severe,inspect
R520075,0.052,0
R715068,0.31,1
```
- `record_id`: as in `data/inspections_test.csv`
- `p_severe`: your probability of a severe defect, between 0 and 1
- `inspect`: your decision, 1 = send to detailed inspection, 0 = do not

Check it first with `python check_submission.py my_submission.csv data/inspections_test.csv`: the app applies
the same checks. Files saved by Excel with `;` and a decimal comma are accepted too.
"""

RULES = [
    "At your **first submission** choose the name shown on the leaderboard and a **personal code**: you need the "
    "code for every later submission. One name per student; do not share your code.",
    "Every valid submission is scored at once on **all the test records** and appears on the leaderboard.",
    "The leaderboard shows your **last valid submission**, not your best one. Ranking: cost per element, lower is "
    "better; equal costs are ranked by the time of submission, earlier first.",
    f"Up to **{lb.MAX_PER_DAY}** submissions per day; the counter resets at midnight (Italian time). Rejected "
    "files are not counted. The challenge does not close.",
    "The project is **individual**. Use only the models seen during the course; no external data and no manual "
    "labelling of the test records.",
]

CHALLENGE_TEXT = f"""
## 🎯 The task
The road agency of the (fictional) Province of Valmira surveys its bridges by drone every year. Between 2021 and
2025 every element photographed was also given a **detailed inspection**, which establishes whether it has a
**severe defect**. From 2026 the agency must choose which elements to inspect.

For every element of the **2026 campaign** (`data/inspections_test.csv`, {board.size:,} records):
1. estimate the probability that its detailed inspection would find a severe defect (column `p_severe`);
2. decide whether to send it to detailed inspection (`inspect` = 1) or not (0).

You may use everything the agency knows **at the moment of the prediction**: the bridge register, the earlier
campaigns with their outcomes, and what was recorded in the current campaign up to the upload. Establishing which
columns satisfy this condition is part of the task.

## 🗂️ The data
| File | Content |
|---|---|
| `data/bridges.csv` | the register: one row per bridge (about 340) |
| `data/inspections_train.csv` | one row per element and campaign, 2021–2025 (8,556 records), with the outcome `severe_defect` |
| `data/inspections_test.csv` | the 2026 campaign, same columns, without outcome: what you predict |
| `data/images/` | thumbnails, PNG, 64 × 64 grey levels, referenced by the column `image_file` |
| `data/sample_submission.csv` | the format of your submission |

`dataset_description.pdf` describes every column: meaning, unit, source and **when** it is recorded. The tables are
exported as they are from the agency's systems: nothing has been cleaned for you, and not every column is what it
looks like.

## 💶 The score
Every test element costs something, depending on your decision and on what the detailed inspection would find:

| | severe defect ($y_i = 1$) | no severe defect ($y_i = 0$) |
|---|---|---|
| **inspect** ($d_i = 1$) | €2,500 | €2,500 |
| **do not inspect** ($d_i = 0$) | €25,000 | €0 |

Your score is the average over the $N$ test elements, in euro per element, and **lower is better**:
"""

COST_FORMULA = r"\mathrm{cost} = \frac{1}{N}\sum_{i=1}^{N}\Big[\,2500\,d_i + 25000\,(1-d_i)\,y_i\Big]"

CHALLENGE_TEXT_END = f"""
Only the column `inspect` enters the cost. On the test set, inspecting everything costs
**€{lb.C_INSP:,.0f}** per element and inspecting nothing **€{NOTHING_COST:,.0f}**: both are on the leaderboard as
grey reference rows. The leaderboard also shows two numbers that **do not change the ranking**:
- the **AUC** of `p_severe`: the probability that an element with a severe defect gets a higher `p_severe` than one
  without; 0.5 is chance, 1 is a perfect ranking;
- the **F1 score** of `inspect`: $F_1 = 2\\cdot\\text{{precision}}\\cdot\\text{{recall}} / (\\text{{precision}} +
  \\text{{recall}})$, with precision the share of inspected elements that have a severe defect and recall the share
  of elements with a severe defect that you inspect.

## 🧭 The test set is not a development set
Every score you see tells you something about the outcomes of the test set, and choosing among many submissions by
their score makes it optimistic, exactly like choosing a model on the test set. This is why the leaderboard shows
your **last** valid submission, not your best one. Your internal estimate and your leaderboard score may disagree:
different bridges, a different year, and about two thousand records cannot separate costs that differ by a hundred
euros. Be ready to explain what you expect, and why.

## 🎓 The exam
There is nothing to hand in. **Submit at least once** before your exam; at the exam, **bring your code** (notebook
or scripts) and tell us the name you used on the leaderboard: we discuss your code, with questions on the models you
used.

## 📋 Rules
- The project is **individual**.
- Use only the **models seen during the course**: linear and logistic regression with regularisation, K-NN, LDA and
  naive Bayes, trees, random forests and boosting, SVMs, PCA and clustering, fully connected neural networks.
- No external data, and no manual labelling of the test records.
- One name and one personal code per student on the leaderboard.
"""

# --------------------------------------------------------------------------- tabs

tab_board, tab_submit, tab_info = st.tabs(["🏆 Leaderboard", "📤 Submit", "📖 Challenge"])

with tab_board:
    table = board.table()
    st.markdown(summary_tiles(table, board.stats()), unsafe_allow_html=True)
    if table["reference"].all():
        st.info("No submissions yet: be the first on the leaderboard!")
    st.markdown(board_html(table), unsafe_allow_html=True)
    st.markdown(
        f"<div class='lb-note'>Last valid submission of every participant, scored on all the {board.size:,} test "
        "records and ranked by cost per element (lower is better); equal costs by time of submission. AUC and F1 "
        "are shown but do not change the ranking. Grey rows: reference strategies, without rank.</div>",
        unsafe_allow_html=True)
    st.button("🔄 Refresh leaderboard")  # any interaction reruns the page with the latest submissions

with tab_submit:
    left, right = st.columns([5, 4], gap="large")
    with left:
        with st.form("submission", clear_on_submit=False, border=True):
            name = st.text_input("Name on the leaderboard", max_chars=40, placeholder="e.g. Ada L.")
            code = st.text_input("Personal code", type="password",
                                 help="On your first submission choose a code (at least 4 characters): you will "
                                      "need it for every later submission with the same name.")
            uploaded = st.file_uploader("Predictions (CSV)", type=["csv"])
            sent = st.form_submit_button("Submit predictions", type="primary", width="stretch")
        if sent:
            with st.spinner("Checking, scoring and saving your submission…"):
                status, message, result = board.submit(name, code, uploaded.name if uploaded else None,
                                                       uploaded.getvalue() if uploaded else None)
            if status == "accepted":
                st.success(message)
                st.markdown(tiles([("Cost per element", f"€{result['cost']:,.0f}"),
                                   ("AUC", fmt(result["auc"], "{:.3f}")), ("F1", fmt(result["f1"], "{:.3f}")),
                                   ("Inspected", f"{result['inspected'] * 100:.1f}%")]), unsafe_allow_html=True)
                note = (f"Rank **{result['rank']}** of {result['of']} · submissions left today: "
                        f"**{result['left']}** of {lb.MAX_PER_DAY}.")
                if result["new"]:
                    note += "  \n🔑 Name registered: keep your personal code, you need it for every next submission."
                st.markdown(note)
            else:
                (st.error if status == "rejected" else st.warning)(message)
    with right:
        with st.container(border=True):
            st.markdown(FORMAT_HELP)
            st.markdown("#### 📋 Rules\n" + "\n".join(f"- {rule}" for rule in RULES))

with tab_info:
    links = [(label, url) for label, url in [("⬇ Download the dataset (ZIP, 26 MB)", DATASET_URL),
                                             ("📄 Challenge brief (PDF)", BRIEF_URL)] if url]
    if links:
        cols = st.columns(len(links) + 2)
        for col, (label, url) in zip(cols, links):
            col.link_button(label, url, type="primary" if label.startswith("⬇") else "secondary", width="stretch")
    if THUMBNAILS_IMAGE.exists():
        st.image(str(THUMBNAILS_IMAGE), width="stretch",
                 caption="Thumbnails from the training campaigns, with the outcome of the detailed inspection: the "
                         "critical zone of an element, about 0.8 m × 0.8 m.")
    st.markdown(CHALLENGE_TEXT)
    st.latex(COST_FORMULA)
    st.markdown(CHALLENGE_TEXT_END)

st.markdown(f'<div class="footer">{COURSE} · University of Perugia</div>', unsafe_allow_html=True)
