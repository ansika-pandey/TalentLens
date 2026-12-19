"""TalentLens: an AI recruiting copilot.
JD -> editable rubric -> blind, evidence-based resume screening -> shortlist -> compare & outreach
-> sourcing strings -> job posting. Streamlit + Groq."""
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote, quote_plus

import pandas as pd
import streamlit as st
from groq import Groq
from pypdf import PdfReader
import docx

# =============================================================== config
# Groq retires models regularly (Llama 3.x was shut down on 16 Aug 2026), so the app discovers what is live.
QUALITY_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "llama-3.3-70b-versatile"]
FAST_MODELS = ["openai/gpt-oss-20b", "llama-3.1-8b-instant"]
MAX_WORKERS = 3
RESUME_CHARS = 3500  # shorter prompts = faster calls and fewer rate-limit hits
MANUAL_MIN_PER_RESUME = 5  # used only for the "time saved" metric

st.set_page_config(page_title="TalentLens | AI Recruiting Copilot", page_icon="🎯",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(135deg,#4f46e5,#7c3aed); color: #fff; padding: 28px 34px;
       border-radius: 16px; margin-bottom: 1.2rem;}
.hero h1 {color:#fff; margin:0; font-size:2.1rem;}
.hero p {margin:.5rem 0 0; opacity:.92; font-size:1.05rem;}
.step-num {font-size:.8rem; font-weight:700; color:#7c3aed; letter-spacing:.06em;}
</style>
""", unsafe_allow_html=True)


def get_api_key():
    """Server-side only: Streamlit secrets or env var. Never from the UI."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.environ.get("GROQ_API_KEY")


if not get_api_key():
    st.error("🔒 This app isn't configured yet. The administrator needs to add GROQ_API_KEY to the app's secrets.")
    st.stop()


@st.cache_resource(ttl=3600, show_spinner=False)
def pick_models():
    """Ask Groq which models this key can use and pick the best quality + fastest available."""
    try:
        live = {m.id for m in Groq(api_key=get_api_key(), max_retries=0).models.list().data}
    except Exception:
        live = set()

    def pick(prefs):
        return next((m for m in prefs if m in live), prefs[0])
    return pick(QUALITY_MODELS), pick(FAST_MODELS)


PRIMARY_MODEL, FALLBACK_MODEL = pick_models()  # quality model, fast model

# =============================================================== LLM + parsing helpers
def llm_json(system, user, temperature=0.2, model=None, max_tokens=None, retries=4):
    """Groq JSON-mode call. On any failure (rate limit, retired model) it switches to the other model right away."""
    client = Groq(api_key=get_api_key(), max_retries=0)
    first = model or PRIMARY_MODEL
    order = [first, FALLBACK_MODEL if first != FALLBACK_MODEL else PRIMARY_MODEL]
    last = None
    for attempt in range(retries):
        m = order[attempt % 2]
        try:
            kw = {"max_tokens": max_tokens} if max_tokens else {}
            if m.startswith("openai/gpt-oss"):
                kw["extra_body"] = {"reasoning_effort": "low"}  # much faster, plenty for extraction tasks
            r = client.chat.completions.create(
                model=m, temperature=temperature, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kw)
            return json.loads(r.choices[0].message.content)
        except Exception as e:
            last = e
            gone = "model_not_found" in str(e) or "404" in str(e)
            time.sleep(0.3 if gone else 1 + attempt)
    raise RuntimeError(f"AI request failed after {retries} attempts: {last}")


def extract_text(name, data: bytes):
    n = name.lower()
    try:
        if n.endswith(".pdf"):
            return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
        if n.endswith(".docx"):
            return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
        return data.decode("utf-8", errors="ignore")
    except Exception:
        return ""


EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?:\+?\d[\d\s().-]{8,}\d)")
URL_RE = re.compile(r"(?:https?://|www\.|linkedin\.com/|github\.com/)\S+", re.I)


def contact_info(text):
    e, p = EMAIL_RE.search(text), PHONE_RE.search(text)
    return (e.group(0) if e else ""), (p.group(0).strip() if p else "")


def redact(text):
    """Best-effort blind screening: hide name (first line), email, phone, links."""
    rows = text.strip().splitlines()
    if rows:
        rows[0] = "[CANDIDATE]"
    t = "\n".join(rows)
    for rx, tag in ((EMAIL_RE, "[EMAIL]"), (PHONE_RE, "[PHONE]"), (URL_RE, "[LINK]")):
        t = rx.sub(tag, t)
    return t


def first_line(text):
    for l in text.splitlines():
        if l.strip():
            return l.strip()[:60]
    return ""


def num(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default


def lines(text):
    return [l.strip("-• \t") for l in text.splitlines() if l.strip()]


def truthy(x):
    return x is True or str(x).lower() in ("true", "yes", "met")


# =============================================================== prompts
JD_SYSTEM = """You are a senior technical recruiter. Convert the job description into a structured screening rubric.
Return ONLY JSON with keys: title (str), seniority (str), location (str), min_years_experience (number),
must_have_skills (list of 4-7 short skill names), nice_to_have_skills (list of str),
knockout_criteria (list of 1-4 hard, objectively checkable requirements, e.g. 'At least 3 years of Python'),
responsibilities (list of str), domain (str)."""

SCREEN_SYSTEM = """Objective resume screener. Judge ONLY against the rubric; ignore name, gender, age, nationality and
college prestige. Use only facts in the resume; never invent.
- A skill that is only listed (no job or project evidence) = found false + a red flag (keyword stuffing).
- Experience = hands-on relevant work; internships count half.
- Knockout status: met | not_met | unclear. Missing information is unclear, never not_met.
- Scores 0-100 (90+ exceptional, 70-89 strong, 50-69 partial, below 50 weak).
Return ONLY JSON: name, current_title, total_years_experience (number),
knockout_results [{criterion, status, evidence (max 10 words)}],
scores {skills_match, experience_relevance, domain_fit, impact_achievements, education_certs},
must_have_evidence [{skill (exact rubric name), found (bool), evidence (quote, max 10 words, or "")}],
strengths (max 2 short), concerns (max 2 short), red_flags (list), summary (max 25 words),
confidence (high|medium|low)."""

QUESTIONS_SYSTEM = """You are an interviewer. From the rubric and the screening notes, return ONLY JSON:
{"questions": [3 sharp interview questions probing the biggest gaps, red flags or unverified claims]}."""

COMPARE_SYSTEM = """You are a hiring-panel advisor. Compare the candidates for the role using ONLY the data given.
Return ONLY JSON with keys: recommendation (3-4 sentences naming who to advance and why, plus any condition),
rows (list of {dimension, notes: {candidate name: short assessment}}) covering 5 dimensions,
risks ({candidate name: main risk to verify in interview})."""

OUTREACH_SYSTEM = """You are a recruiter writing a first outreach email. Return ONLY JSON with keys subject (str), body (str).
Rules: under 130 words, address the candidate by first name, mention 1-2 genuine specifics from their background (use the
evidence given, do not exaggerate), say why the role fits them, one clear call to action (a 20-minute call), no hype, no
salary claims, match the requested tone, sign off with the recruiter's name and company."""

SOURCING_SYSTEM = """You are a sourcing expert. Given a role rubric return ONLY JSON with keys:
alt_job_titles (6-8 title variants), skill_synonyms (object: skill -> list of synonyms),
linkedin_boolean (one LinkedIn-style Boolean string using AND, OR, NOT, quotes and parentheses),
google_xray (one Google X-ray string starting with site:linkedin.com/in/ ),
github_search (a GitHub search string if relevant, else ""),
tips (3 short, role-specific sourcing tips)."""

POST_SYSTEM = """You are an employer-branding copywriter and talent-acquisition strategist.
From the job description return ONLY JSON with keys:
job_title (str),
posting_markdown (str: ready-to-publish posting with sections: About the role, What you'll do, What you'll bring,
Nice to have, What we offer, How to apply. Inclusive, specific, no fluff, no gendered or age-coded wording),
short_post (str under 600 chars for social feeds, with 3 hashtags),
platforms (list of 5-6 objects {platform, why, best_for, cost (Free/Paid/Freemium), priority (1-6, 1 is best)}; choose
platforms that fit the role type AND the job location, e.g. for India consider LinkedIn, Naukri, Indeed, Foundit, Instahyre,
Cutshort, Wellfound, college placement cells),
inclusivity_notes (list of short strings)."""

DEFAULT_WEIGHTS = {"skills_match": 35, "experience_relevance": 25, "domain_fit": 15,
                   "impact_achievements": 15, "education_certs": 10}

# =============================================================== demo data
DEMO_JD = """Senior Data Analyst, Retail Analytics (Mumbai, hybrid)

We are looking for a Senior Data Analyst to own reporting and experimentation for our e-commerce business.
You will build dashboards in Power BI, write complex SQL on our cloud warehouse, run A/B tests and present insights
to business leaders.

Requirements: 4+ years of hands-on data analytics experience; strong SQL; Power BI; Python (pandas) for analysis;
experience designing and reading A/B tests; excellent stakeholder communication. Must be based in Mumbai or willing
to relocate. Nice to have: dbt, Azure, retail or e-commerce domain experience."""

DEMO_RUBRIC = {
    "title": "Senior Data Analyst", "seniority": "Senior", "location": "Mumbai (hybrid)",
    "min_years_experience": 4,
    "must_have_skills": ["SQL", "Power BI", "Python", "A/B testing", "Stakeholder communication"],
    "nice_to_have_skills": ["dbt", "Azure", "Retail / e-commerce domain"],
    "knockout_criteria": ["At least 4 years of hands-on data analytics experience",
                          "Based in Mumbai or willing to relocate to Mumbai"],
    "responsibilities": ["Build Power BI dashboards", "Write complex SQL", "Run A/B tests", "Present insights"],
    "domain": "Retail / e-commerce analytics",
}

DEMO_RESUMES = {
    "Aarav_Mehta.txt": """Aarav Mehta
Senior Data Analyst | Mumbai, India | aarav.mehta@example.com | +91 98200 11111
FashionKart (e-commerce), Senior Data Analyst, 2021-present: Built Power BI dashboards used by 40+ category managers, cutting weekly reporting time by 60%. Wrote complex SQL (window functions, CTEs) on a 2 TB Snowflake warehouse. Designed and analysed 25+ A/B tests on checkout flow; one test lifted conversion 4.2%. Python (pandas) for cohort and churn analysis. Presented monthly to VP-level stakeholders.
RetailEdge, Data Analyst, 2018-2021: demand forecasting reports, dbt models, Azure Synapse.
B.E. Computer Engineering, Mumbai University""",
    "Priya_Nair.txt": """Priya Nair
Bengaluru, India (not open to relocation, prefers remote) | priya.nair@example.com
Data Analyst, 5 years: SQL expert (PostgreSQL, BigQuery), Tableau dashboards for logistics KPIs, Python automation scripts that saved 15 hrs/week. Ran pricing experiments with A/B and significance testing. Shared insights with product and ops leads weekly. No Power BI experience; Tableau certified.""",
    "Rohan_Verma.txt": """Rohan Verma
Mumbai | rohan.v@example.com
Skills: SQL, Power BI, Python, R, Tableau, Spark, Hadoop, Kafka, Airflow, TensorFlow, PyTorch, NLP, Computer Vision, AWS, Azure, GCP, Snowflake, dbt, Excel, A/B testing, Machine Learning, Deep Learning, Blockchain
Experience: Data Analyst Intern, 6 months (2024). Junior Analyst, 10 months (2025): worked on reports and dashboards.
BSc IT, 2024""",
    "Sneha_Kulkarni.txt": """Sneha Kulkarni
Pune, happy to relocate to Mumbai | sneha.k@example.com
Business Analyst then Data Analyst, 4 years 2 months. SQL (MySQL, SQL Server) daily; Power BI dashboards for sales and inventory adopted by 3 regional heads; advanced Excel. Led weekly stakeholder reviews and trained 12 users. No Python or formal A/B testing yet, currently learning pandas. Retail domain: 3 years at a supermarket chain.""",
    "Karan_Shah.txt": """Karan Shah
Mumbai | karan.shah@example.com
8 years in finance operations (reconciliation, MIS reporting, Excel macros). Career switch: 2025 data analytics bootcamp, then 1 year as Junior Data Analyst at a fintech startup: SQL queries, Power BI reports, basic Python (pandas). Capstone: customer churn analysis on a telecom dataset. Strong communicator, managed client relationships in finance.""",
    "Neha_Iyer.txt": """Neha Iyer
Mumbai | neha.iyer@example.com
Analytics Manager, 9 years. Led a team of 6 analysts at a retail bank and an e-commerce marketplace. Power BI (enterprise rollout), SQL, Python (scikit-learn propensity models), built an experimentation framework with 60+ A/B tests. Presents to CXOs. dbt and Azure Data Factory. Still hands-on, builds core models weekly. MBA Analytics.""",
}

# =============================================================== state + navigation
PAGES = ["🏠 Overview", "1 · Role setup", "2 · Screen resumes", "3 · Shortlist",
         "4 · Compare & reach out", "5 · Source candidates", "6 · Publish the job"]
st.session_state.setdefault("page", PAGES[0])
for _k, _v in DEFAULT_WEIGHTS.items():
    st.session_state.setdefault(f"w_{_k}", _v)
st.session_state.setdefault("thr_short", 75)
st.session_state.setdefault("thr_maybe", 60)
st.session_state.setdefault("blind", True)
st.session_state.setdefault("fast", True)


def go(p):
    st.session_state.page = p


def load_demo():
    st.session_state["jd_saved"] = DEMO_JD
    st.session_state["jd_text"] = DEMO_JD
    st.session_state["rubric"] = json.loads(json.dumps(DEMO_RUBRIC))
    st.session_state["_rubric_dirty"] = True
    st.session_state["demo_resumes"] = dict(DEMO_RESUMES)
    for k in ("results", "decisions", "compare", "sourcing", "post", "run_stats"):
        st.session_state.pop(k, None)
    st.session_state.page = PAGES[2]


def settings():
    w = {k: st.session_state[f"w_{k}"] for k in DEFAULT_WEIGHTS}
    return w, st.session_state["thr_short"], st.session_state["thr_maybe"]


def weighted(scores, w):
    tot = sum(w.values()) or 1
    return round(sum(num(scores.get(k)) * v for k, v in w.items()) / tot, 1)


def build_rows():
    w, t_short, t_maybe = settings()
    rows = []
    for c in st.session_state.get("results", []):
        ko = c.get("knockout_results", [])
        failed = [k.get("criterion", "") for k in ko if str(k.get("status", "")).lower() == "not_met"]
        unclear = [k.get("criterion", "") for k in ko if str(k.get("status", "")).lower() == "unclear"]
        score = weighted(c.get("scores", {}), w)
        if failed:
            verdict = "❌ Not eligible"
        elif score >= t_short:
            verdict = "⭐ Shortlist"
        elif score >= t_maybe:
            verdict = "🟡 Maybe"
        else:
            verdict = "🔻 Weak fit"
        flags = []
        if str(c.get("confidence", "")).lower() == "low":
            flags.append("⚠️ low confidence")
        if c.get("red_flags"):
            flags.append(f"🚩 {len(c['red_flags'])} red flag(s)")
        if unclear:
            flags.append("🔍 verify eligibility")
        rows.append({"file": c["file"], "name": c.get("name") or c["file"], "title": c.get("current_title", ""),
                     "years": num(c.get("total_years_experience")), "score": score, "verdict": verdict,
                     "failed": failed, "confidence": c.get("confidence", ""), "flags": ", ".join(flags), "_c": c})
    rows.sort(key=lambda r: (bool(r["failed"]), -r["score"]))
    return rows


def persisted(key, default):
    """Widget keys are dropped when their page isn't rendered; re-seed them from saved data."""
    if key not in st.session_state:
        st.session_state[key] = default


# =============================================================== sidebar
with st.sidebar:
    st.markdown("## 🎯 TalentLens")
    st.caption("AI recruiting copilot")
    st.radio("Workflow", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    rubric_ok = bool(st.session_state.get("rubric"))
    n_res = len(st.session_state.get("results", []))
    n_dec = sum(1 for v in st.session_state.get("decisions", {}).values() if v != "Undecided")
    st.markdown(f"{'✅' if rubric_ok else '⬜'} Rubric ready  \n"
                f"{'✅' if n_res else '⬜'} {n_res} resumes screened  \n"
                f"{'✅' if n_dec else '⬜'} {n_dec} decisions made")
    st.button("🚀 Load demo data", on_click=load_demo, help="Pre-fills a sample JD and 6 sample resumes.")
    with st.expander("⚙️ Screening settings"):
        st.toggle("Blind screening", key="blind",
                  help="Hides name, email, phone and links from the AI to reduce bias. Identity is revealed at outreach.")
        st.toggle("⚡ Fast mode", key="fast",
                  help="Screens with a smaller, much faster model. Turn off for maximum accuracy (slower).")
        st.markdown("**Scoring weights**")
        for k in DEFAULT_WEIGHTS:
            st.slider(k.replace("_", " ").title(), 0, 100, key=f"w_{k}")
        st.slider("Shortlist threshold", 50, 95, key="thr_short")
        st.slider("'Maybe' threshold", 30, 90, key="thr_maybe")

# =============================================================== pages
def page_overview():
    st.markdown("""<div class="hero"><h1>From 500 resumes to a defensible shortlist.</h1>
    <p>TalentLens follows how recruiters really work: define the bar, screen fairly, explain every pick,
    then source, reach out and publish.</p></div>""", unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1])
    c1.button("🚀 Try it with demo data", type="primary", on_click=load_demo)
    c2.button("Start with my own JD →", on_click=go, args=(PAGES[1],))
    st.markdown("### The recruiter workflow, automated")
    steps = [("1 · Define the bar", "Paste a JD. The AI drafts must-haves and knockout criteria. You edit and approve."),
             ("2 · Screen fairly", "Eligibility check first, then weighted scoring. Blind mode hides names and contact info."),
             ("3 · Explainable shortlist", "Every score comes with evidence quotes, red flags and a skills matrix."),
             ("4 · Decide & reach out", "Head-to-head comparison, interview questions and personalised outreach drafts."),
             ("5 · Source more", "LinkedIn Boolean, Google X-ray and GitHub strings, one click to open."),
             ("6 · Publish", "A ready-to-post job ad and the best platforms to post it on.")]
    for row in (steps[:3], steps[3:]):
        cols = st.columns(3)
        for col, (t, d) in zip(cols, row):
            with col.container(border=True):
                st.markdown(f"**{t}**")
                st.caption(d)
    st.markdown("### Why it is different")
    st.markdown("- **Human in the loop:** the AI ranks and explains; the recruiter decides. Nobody is auto-rejected on missing information.\n"
                "- **Evidence, not vibes:** each must-have is backed by a quote from the resume, and keyword stuffing is flagged.\n"
                "- **Bias-aware:** blind screening and a prompt that ignores name, gender, age and college prestige.")


def page_role():
    st.markdown('<div class="step-num">STEP 1</div>', unsafe_allow_html=True)
    st.header("Role setup")
    st.caption("Paste the JD. The AI turns it into a screening rubric you can edit. Your edits drive the screening.")
    persisted("jd_text", st.session_state.get("jd_saved", ""))
    jd = st.text_area("Job description", height=260, key="jd_text")
    st.session_state["jd_saved"] = jd
    if st.button("✨ Build screening rubric", type="primary"):
        if not jd.strip():
            st.warning("Paste a job description first.")
        else:
            with st.spinner("Reading the JD like a recruiter..."):
                try:
                    st.session_state["rubric"] = llm_json(JD_SYSTEM, jd)
                    st.session_state["_rubric_dirty"] = True
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    r = st.session_state.get("rubric")
    if not r:
        return
    if st.session_state.pop("_rubric_dirty", False):
        for k in ("r_title", "r_loc", "r_years", "r_domain", "r_must", "r_nice", "r_ko"):
            st.session_state.pop(k, None)
    persisted("r_title", r.get("title", ""))
    persisted("r_loc", r.get("location", ""))
    persisted("r_years", float(num(r.get("min_years_experience"))))
    persisted("r_domain", r.get("domain", ""))
    persisted("r_must", "\n".join(r.get("must_have_skills", [])))
    persisted("r_nice", "\n".join(r.get("nice_to_have_skills", [])))
    persisted("r_ko", "\n".join(r.get("knockout_criteria", [])))

    st.divider()
    st.subheader("Screening rubric (editable)")
    a, b = st.columns(2)
    a.text_input("Title", key="r_title")
    b.text_input("Location", key="r_loc")
    a.number_input("Minimum years of experience", 0.0, 40.0, step=0.5, key="r_years")
    b.text_input("Domain", key="r_domain")
    a.text_area("Must-have skills (one per line)", height=170, key="r_must")
    b.text_area("Nice-to-have skills", height=170, key="r_nice")
    st.text_area("Knockout criteria: failing any one makes a candidate ineligible (one per line)", height=110, key="r_ko")
    r.update(title=st.session_state["r_title"], location=st.session_state["r_loc"],
             min_years_experience=st.session_state["r_years"], domain=st.session_state["r_domain"],
             must_have_skills=lines(st.session_state["r_must"]), nice_to_have_skills=lines(st.session_state["r_nice"]),
             knockout_criteria=lines(st.session_state["r_ko"]))
    st.button("Next: screen resumes →", type="primary", on_click=go, args=(PAGES[2],))


@st.cache_data(show_spinner=False, max_entries=500)
def screen_llm(body, rubric_json, fast):
    """Cached: re-screening the same resume against the same rubric is instant."""
    return llm_json(SCREEN_SYSTEM, f"RUBRIC:\n{rubric_json}\n\nRESUME:\n{body}", temperature=0.1,
                    model=FALLBACK_MODEL if fast else PRIMARY_MODEL, max_tokens=2000)


def screen_one(fname, text, rubric, blind, fast):
    email, phone = contact_info(text)
    body = (redact(text) if blind else text)[:RESUME_CHARS]
    out = dict(screen_llm(body, json.dumps(rubric, sort_keys=True), fast))
    out.update(file=fname, email=email, phone=phone, real_name=first_line(text))
    if blind:
        out["name"] = os.path.splitext(fname)[0].replace("_", " ")
    return out


def page_screen():
    st.markdown('<div class="step-num">STEP 2</div>', unsafe_allow_html=True)
    st.header("Screen resumes")
    rubric = st.session_state.get("rubric")
    if not rubric:
        st.info("Set up the role first.")
        st.button("Go to role setup →", on_click=go, args=(PAGES[1],))
        return
    blind = st.session_state["blind"]
    st.caption(f"Screening for **{rubric.get('title', '')}** · "
               f"{'🕶️ Blind mode ON (name and contact hidden from the AI)' if blind else 'Blind mode off'} · "
               "change settings in the sidebar")
    files = st.file_uploader("Upload resumes (PDF, DOCX or TXT)", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    demo = st.session_state.get("demo_resumes", {})
    if demo:
        with st.expander(f"📎 {len(demo)} demo resumes loaded"):
            st.write(", ".join(demo))
            if st.button("Remove demo resumes"):
                st.session_state.pop("demo_resumes")
                st.rerun()

    if st.button("🔍 Screen all resumes", type="primary"):
        payload = {f.name: extract_text(f.name, f.getvalue()) for f in files}
        payload.update(demo)
        empty = [n for n, t in payload.items() if len(t.strip()) < 50]
        payload = {n: t for n, t in payload.items() if len(t.strip()) >= 50}
        if empty:
            st.warning("No readable text in: " + ", ".join(empty) + " (scanned image PDFs are not supported).")
        if not payload:
            st.warning("Upload at least one resume, or load the demo data.")
            return
        results, errors, t0 = [], [], time.time()
        with st.status(f"Screening {len(payload)} resumes...", expanded=True) as status:
            bar = st.progress(0.0)
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futs = {ex.submit(screen_one, n, t, rubric, blind, st.session_state['fast']): n for n, t in payload.items()}
                for i, fut in enumerate(as_completed(futs), 1):
                    try:
                        results.append(fut.result())
                        st.write(f"✅ {futs[fut]}")
                    except Exception as e:
                        errors.append(f"{futs[fut]}: {str(e)[:100]}")
                        st.write(f"⚠️ {futs[fut]} failed")
                    bar.progress(i / len(payload))
            status.update(label="Screening complete", state="complete", expanded=False)
        st.session_state["results"] = results
        st.session_state["decisions"] = {}
        st.session_state["run_stats"] = {"n": len(results), "secs": round(time.time() - t0)}
        for k in ("compare",):
            st.session_state.pop(k, None)
        if errors:
            st.warning("Some resumes failed: " + "; ".join(errors))
        if results:
            st.success(f"Screened {len(results)} resumes in {round(time.time() - t0)}s.")
            st.button("View ranked shortlist →", type="primary", on_click=go, args=(PAGES[3],))
    elif st.session_state.get("results"):
        st.button("View ranked shortlist →", type="primary", on_click=go, args=(PAGES[3],))


DECISIONS = ["Undecided", "Shortlist", "Hold", "Reject"]


def page_shortlist():
    st.markdown('<div class="step-num">STEP 3</div>', unsafe_allow_html=True)
    st.header("Ranked shortlist")
    rows = build_rows()
    if not rows:
        st.info("Screen some resumes first.")
        st.button("Go to screening →", on_click=go, args=(PAGES[2],))
        return
    rubric = st.session_state.get("rubric", {})
    stats = st.session_state.get("run_stats", {"n": len(rows), "secs": 0})
    saved = max(0, stats["n"] * MANUAL_MIN_PER_RESUME - round(stats["secs"] / 60))
    m = st.columns(5)
    m[0].metric("Screened", len(rows))
    m[1].metric("⭐ Shortlist", sum(r["verdict"].startswith("⭐") for r in rows))
    m[2].metric("🟡 Maybe", sum(r["verdict"].startswith("🟡") for r in rows))
    m[3].metric("❌ Not eligible", sum(r["verdict"].startswith("❌") for r in rows))
    m[4].metric("Time saved", f"~{saved} min", help=f"Assumes {MANUAL_MIN_PER_RESUME} min of manual review per resume.")

    f = st.radio("Show", ["All", "Shortlist", "Maybe", "Weak fit", "Not eligible"], horizontal=True)
    show = [r for r in rows if f == "All" or f in r["verdict"]]
    decisions = st.session_state.setdefault("decisions", {})
    df = pd.DataFrame([{"Rank": i + 1, "Verdict": r["verdict"], "Candidate": r["name"], "Current role": r["title"],
                        "Exp (yrs)": r["years"], "Match": r["score"], "Confidence": r["confidence"],
                        "Flags": r["flags"], "Decision": decisions.get(r["file"], "Undecided")}
                       for i, r in enumerate(show)])
    if not df.empty:
        st.dataframe(df, hide_index=True, column_config={
            "Match": st.column_config.ProgressColumn("Match", min_value=0, max_value=100, format="%.0f")})

    with st.expander("🧩 Skills coverage matrix (evidence-backed)", expanded=True):
        must = rubric.get("must_have_skills", [])
        mat = []
        for r in show:
            ev = {str(e.get("skill", "")).lower(): e for e in r["_c"].get("must_have_evidence", []) if isinstance(e, dict)}
            mat.append({"Candidate": r["name"], **{s: ("✅" if truthy(ev.get(s.lower(), {}).get("found")) else "❌")
                                                  for s in must}})
        if mat:
            st.dataframe(pd.DataFrame(mat), hide_index=True)

    st.subheader("Why each candidate ranks where they do")
    for r in show:
        c = r["_c"]
        with st.expander(f"{r['verdict']}  ·  {r['name']}  ·  {r['score']:.0f}/100"):
            st.write(c.get("summary", ""))
            if r["failed"]:
                st.error("Failed knockout: " + "; ".join(r["failed"]))
            if c.get("red_flags"):
                st.warning("🚩 " + " | ".join(map(str, c["red_flags"])))
            a, b = st.columns(2)
            a.markdown("**Strengths**\n" + "\n".join(f"- {s}" for s in c.get("strengths", [])))
            b.markdown("**Concerns**\n" + "\n".join(f"- {s}" for s in c.get("concerns", [])))
            st.markdown("**Eligibility check**")
            for k in c.get("knockout_results", []):
                icon = {"met": "✅", "not_met": "❌"}.get(str(k.get("status", "")).lower(), "❔")
                st.markdown(f"{icon} {k.get('criterion', '')}  \n<small>{k.get('evidence', '')}</small>", unsafe_allow_html=True)
            ev = [e for e in c.get("must_have_evidence", []) if isinstance(e, dict)]
            if ev:
                st.markdown("**Evidence from resume**")
                st.dataframe(pd.DataFrame([{"Skill": e.get("skill"), "Found": "✅" if truthy(e.get("found")) else "❌",
                                            "Evidence": e.get("evidence", "")} for e in ev]), hide_index=True)
            st.bar_chart(pd.Series({k: num(v) for k, v in c.get("scores", {}).items()}))
            if c.get("interview_questions"):
                st.markdown("**Interview questions to ask**\n" +
                            "\n".join(f"{i}. {q}" for i, q in enumerate(c["interview_questions"], 1)))
            elif st.button("💬 Generate interview questions", key=f"iq_{r['file']}"):
                with st.spinner("Thinking..."):
                    try:
                        notes = {k: c.get(k) for k in ("summary", "concerns", "red_flags", "must_have_evidence")}
                        c["interview_questions"] = llm_json(
                            QUESTIONS_SYSTEM, json.dumps({"rubric": rubric, "notes": notes}),
                            model=FALLBACK_MODEL, max_tokens=1000).get("questions", [])
                        st.markdown("**Interview questions to ask**\n" +
                                    "\n".join(f"{i}. {q}" for i, q in enumerate(c["interview_questions"], 1)))
                    except Exception as e:
                        st.error(str(e))
            key = f"dec_{r['file']}"
            persisted(key, decisions.get(r["file"], "Undecided"))
            st.selectbox("Your decision", DECISIONS, key=key)
            decisions[r["file"]] = st.session_state[key]
    st.button("Next: compare & reach out →", type="primary", on_click=go, args=(PAGES[4],))


def page_outreach():
    st.markdown('<div class="step-num">STEP 4</div>', unsafe_allow_html=True)
    st.header("Compare & reach out")
    rows = build_rows()
    if not rows:
        st.info("Screen some resumes first.")
        return
    rubric = st.session_state.get("rubric", {})
    eligible = [r for r in rows if not r["failed"]]
    labels = {f"{r['name']} ({r['score']:.0f})": r for r in rows}

    st.subheader("Head-to-head comparison")
    default = [l for l in labels if labels[l] in eligible][:3]
    pick = st.multiselect("Pick 2 or 3 candidates", list(labels), default=default, max_selections=3)
    if st.button("⚖️ Compare") and len(pick) >= 2:
        data = [{"name": labels[l]["name"], "score": labels[l]["score"], "years": labels[l]["years"],
                 "strengths": labels[l]["_c"].get("strengths"), "concerns": labels[l]["_c"].get("concerns"),
                 "red_flags": labels[l]["_c"].get("red_flags"), "evidence": labels[l]["_c"].get("must_have_evidence")}
                for l in pick]
        with st.spinner("Comparing..."):
            try:
                st.session_state["compare"] = llm_json(COMPARE_SYSTEM, json.dumps({"role": rubric, "candidates": data}))
            except Exception as e:
                st.error(str(e))
    cmp_ = st.session_state.get("compare")
    if cmp_:
        st.info(cmp_.get("recommendation", ""))
        tbl = [{"Dimension": d.get("dimension", ""), **(d.get("notes") or {})} for d in cmp_.get("rows", [])]
        if tbl:
            st.dataframe(pd.DataFrame(tbl), hide_index=True)
        if cmp_.get("risks"):
            st.markdown("**Risks to probe in interview**\n" + "\n".join(f"- **{k}:** {v}" for k, v in cmp_["risks"].items()))

    st.divider()
    st.subheader("Personalised outreach")
    st.caption("Blind screening ends here: contact details are revealed only for candidates you choose to approach.")
    who = st.selectbox("Candidate", list(labels), index=0)
    r = labels[who]
    c = r["_c"]
    st.write(f"**{c.get('real_name') or r['name']}** · {c.get('email') or 'no email found'} · {c.get('phone') or 'no phone found'}")
    a, b, d = st.columns(3)
    recruiter = a.text_input("Your name", value="Alex")
    company = b.text_input("Company", value="Acme")
    tone = d.selectbox("Tone", ["Warm and professional", "Concise and direct", "Friendly and casual"])
    if st.button("✉️ Draft email", type="primary"):
        ctx = {"candidate": c.get("real_name") or r["name"], "role": rubric.get("title"), "recruiter": recruiter,
               "company": company, "tone": tone, "current_title": r["title"], "strengths": c.get("strengths"),
               "evidence": c.get("must_have_evidence")}
        with st.spinner("Writing..."):
            try:
                st.session_state["email"] = llm_json(OUTREACH_SYSTEM, json.dumps(ctx), 0.6)
            except Exception as e:
                st.error(str(e))
    em = st.session_state.get("email")
    if em:
        st.text_input("Subject", em.get("subject", ""))
        st.code(em.get("body", ""), language=None)
        if c.get("email"):
            st.link_button("Open in email app", f"mailto:{c['email']}?subject={quote(em.get('subject', ''))}&body={quote(em.get('body', ''))}")

    st.divider()
    decisions = st.session_state.get("decisions", {})
    export = pd.DataFrame([{"rank": i + 1, "candidate": r["_c"].get("real_name") or r["name"], "verdict": r["verdict"],
                            "match_score": r["score"], "decision": decisions.get(r["file"], "Undecided"),
                            "email": r["_c"].get("email", ""), "phone": r["_c"].get("phone", ""),
                            "summary": r["_c"].get("summary", "")} for i, r in enumerate(rows)])
    st.download_button("⬇️ Export ranked candidates (CSV)", export.to_csv(index=False), "talentlens_shortlist.csv", "text/csv")


def page_sourcing():
    st.markdown('<div class="step-num">STEP 5</div>', unsafe_allow_html=True)
    st.header("Source more candidates")
    st.caption("Search strings that find passive candidates on LinkedIn, Google and GitHub.")
    rubric = st.session_state.get("rubric")
    if not rubric:
        st.info("Set up the role first.")
        return
    if st.button("🔎 Generate search strings", type="primary"):
        with st.spinner("Crafting search strings..."):
            try:
                st.session_state["sourcing"] = llm_json(SOURCING_SYSTEM, json.dumps(rubric))
            except Exception as e:
                st.error(str(e))
    s = st.session_state.get("sourcing")
    if not s:
        return
    st.markdown("**LinkedIn Boolean**")
    st.code(s.get("linkedin_boolean", ""), language=None)
    st.link_button("Search on LinkedIn", "https://www.linkedin.com/search/results/people/?keywords=" + quote_plus(s.get("linkedin_boolean", "")))
    st.markdown("**Google X-ray** (no Recruiter licence needed)")
    st.code(s.get("google_xray", ""), language=None)
    st.link_button("Search on Google", "https://www.google.com/search?q=" + quote_plus(s.get("google_xray", "")))
    if s.get("github_search"):
        st.markdown("**GitHub**")
        st.code(s["github_search"], language=None)
    st.markdown("**Alternate job titles:** " + ", ".join(s.get("alt_job_titles", [])))
    with st.expander("Skill synonyms"):
        st.json(s.get("skill_synonyms", {}))
    st.markdown("**Sourcing tips**\n" + "\n".join(f"- {t}" for t in s.get("tips", [])))


def page_publish():
    st.markdown('<div class="step-num">STEP 6</div>', unsafe_allow_html=True)
    st.header("Publish the job")
    jd = st.session_state.get("jd_saved", "")
    if not jd.strip():
        st.info("Paste a JD in Role setup first.")
        return
    a, b, c = st.columns(3)
    company = a.text_input("Company name")
    salary = b.text_input("Salary range (optional)")
    apply_to = c.text_input("How to apply (email or link)")
    if st.button("📝 Create job posting", type="primary"):
        with st.spinner("Writing the posting and choosing platforms..."):
            try:
                st.session_state["post"] = llm_json(
                    POST_SYSTEM, f"Company: {company}\nSalary: {salary}\nApply via: {apply_to}\n\nJD:\n{jd}", 0.5)
            except Exception as e:
                st.error(str(e))
    p = st.session_state.get("post")
    if not p:
        return
    left, right = st.columns([3, 2])
    with left:
        st.subheader(p.get("job_title", ""))
        st.markdown(p.get("posting_markdown", ""))
        st.download_button("⬇️ Download posting (.md)", p.get("posting_markdown", ""), "job_posting.md")
    with right:
        st.markdown("**Where to post it**")
        plats = sorted(p.get("platforms", []), key=lambda x: num(x.get("priority"), 9))
        for x in plats:
            with st.container(border=True):
                st.markdown(f"**{x.get('platform')}** · {x.get('cost', '')} · priority {x.get('priority', '')}")
                st.caption(f"{x.get('why', '')} Best for: {x.get('best_for', '')}")
        st.markdown("**Short social version**")
        st.code(p.get("short_post", ""), language=None)
        if p.get("inclusivity_notes"):
            st.markdown("**Inclusivity check**\n" + "\n".join(f"- {n}" for n in p["inclusivity_notes"]))


{PAGES[0]: page_overview, PAGES[1]: page_role, PAGES[2]: page_screen, PAGES[3]: page_shortlist,
 PAGES[4]: page_outreach, PAGES[5]: page_sourcing, PAGES[6]: page_publish}[st.session_state.page]()
