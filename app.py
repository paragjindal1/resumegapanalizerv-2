# ================== STEP 1: LOAD MODULES ==================

import html
import io
import json
import os
import re

import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pypdf import PdfReader
from streamlit_pdf_viewer import pdf_viewer
from tavily import TavilyClient


# ================== STEP 2: PAGE CONFIG & SESSION STATE ==================

st.set_page_config(
    page_title="AI Resume & Skill Gap Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

SESSION_DEFAULTS = {
    "analysis_result": None,
    "resume_text": None,
    "redrawn_html": None,
    "job_code": None,
    # Inputs captured at analysis time, so results stay consistent
    # even if the user edits the form afterwards.
    "analyzed_job": None,
    "analyzed_location": None,
}
for key, default in SESSION_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ================== STEP 3: CUSTOM STYLING (DARK THEME) ==================
# Base colours come from .streamlit/config.toml; this CSS adds the accents.

st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">

    <style>
    :root {
        --bg-dark:         #0A0F0D;
        --panel-bg:        #121A15;
        --panel-card:      #18231C;
        --border-color:    #293B2F;
        --primary-amber:   #F59E0B;
        --primary-emerald: #10B981;
        --text-main:       #ECFDF5;
        --text-muted:      #A7B3AC;
    }

    .stApp { font-family: 'Inter', sans-serif; }

    header[data-testid="stHeader"] { background: transparent; }

    section[data-testid="stSidebar"] {
        background-color: var(--panel-bg);
        border-right: 1px solid var(--border-color);
    }

    .sidebar-header {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--primary-amber);
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
        border-bottom: 1px dashed var(--border-color);
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 700;
    }

    .main-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #10B981 0%, #34D399 50%, #F59E0B 100%);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        font-size: 0.95rem;
        color: var(--text-muted);
        font-family: 'JetBrains Mono', monospace;
        margin-bottom: 1.5rem;
    }

    /* Cards: bordered st.container(key="card-...") */
    div[class*="st-key-card"] {
        background-color: var(--panel-card);
        border: 1px solid var(--border-color) !important;
        border-radius: 10px;
        padding: 1.25rem;
        transition: border-color 0.2s ease-in-out, box-shadow 0.2s ease-in-out;
    }
    div[class*="st-key-card"]:hover {
        border-color: rgba(52, 211, 153, 0.45) !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }

    /* Pill badges */
    .badge-pill {
        display: inline-block;
        padding: 0.3rem 0.75rem;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.25rem;
        font-family: 'JetBrains Mono', monospace;
    }
    .badge-match   { background: rgba(16,185,129,.15); color: #34D399; border: 1px solid rgba(16,185,129,.4); }
    .badge-missing { background: rgba(244,63,94,.15);  color: #FB7185; border: 1px solid rgba(244,63,94,.4); }
    .badge-keyword { background: rgba(6,182,212,.15);  color: #22D3EE; border: 1px solid rgba(6,182,212,.4); }

    /* Buttons, including download buttons */
    .stButton button,
    .stDownloadButton button {
        background: linear-gradient(135deg, var(--primary-emerald), #059669);
        color: #FFFFFF !important;
        border: none;
        border-radius: 6px;
        padding: 0.6em 1.4em;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.2s ease-in-out;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.25);
    }
    .stButton button { width: 100%; }
    .stButton button p,
    .stDownloadButton button p { color: #FFFFFF !important; }
    .stButton button:hover,
    .stDownloadButton button:hover {
        background: linear-gradient(135deg, #34D399, var(--primary-emerald));
        box-shadow: 0 6px 16px rgba(16, 185, 129, 0.4);
        transform: translateY(-1px);
        color: #FFFFFF !important;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-weight: 600;
        padding: 0.8rem 1.2rem;
    }
    button[data-baseweb="tab"] p { font-size: 0.95rem; }

    /* Progress bar */
    div[data-testid="stProgress"] div[role="progressbar"] > div > div > div {
        background: linear-gradient(90deg, #F59E0B, #10B981, #34D399);
    }

    /* Score */
    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 3rem;
        font-weight: 800;
        line-height: 1;
        margin: 0.25rem 0 1rem 0;
    }
    .metric-high { color: #34D399; }
    .metric-med  { color: #FBBF24; }
    .metric-low  { color: #FB7185; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">⚡ AI Resume & Skill Gap Analyzer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Bridge your qualifications to target career opportunities with AI precision</div>',
    unsafe_allow_html=True,
)


# ================== STEP 4: SIDEBAR CONFIGURATION ==================

def server_secret(name):
    """A key configured by whoever deploys the app (env var or st.secrets)."""
    value = os.environ.get(name, "")
    if not value:
        try:
            value = st.secrets.get(name, "")
        except Exception:
            value = ""
    return value


SERVER_GOOGLE_KEY = server_secret("GOOGLE_API_KEY")
SERVER_TAVILY_KEY = server_secret("TAVILY_API_KEY")

with st.sidebar:
    st.markdown('<div class="sidebar-header">🛠️ Configuration & Credentials</div>', unsafe_allow_html=True)

    # Keys typed here live only in this browser session. They are never written
    # to os.environ (which is shared by every visitor of a deployed app) and the
    # server's own key is never pre-filled into the field.
    user_google_key = st.text_input(
        "Google Gemini API Key",
        type="password",
        placeholder="Using server key" if SERVER_GOOGLE_KEY else "Paste your key",
        help="Get a key from Google AI Studio",
    )
    user_tavily_key = st.text_input(
        "Tavily Search API Key (Optional)",
        type="password",
        placeholder="Using server key" if SERVER_TAVILY_KEY else "Optional",
        help="Enables live web job search",
    )

    GOOGLE_API_KEY = user_google_key.strip() or SERVER_GOOGLE_KEY
    TAVILY_API_KEY = user_tavily_key.strip() or SERVER_TAVILY_KEY

    if GOOGLE_API_KEY:
        st.success("Gemini API key ready", icon="✅")
    else:
        st.info("Provide a Google API key to enable AI analysis", icon="🔑")

    st.divider()
    st.markdown('<div class="sidebar-header">⚙️ Model Settings</div>', unsafe_allow_html=True)

    selected_model_name = st.selectbox(
        "Gemini Model",
        options=["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        index=0,
    )
    temperature = st.slider("Creativity (Temperature)", min_value=0.0, max_value=1.0, value=0.3, step=0.1)


# ================== STEP 5: HELPERS ==================

def get_llm():
    if not GOOGLE_API_KEY:
        return None
    return ChatGoogleGenerativeAI(
        model=selected_model_name,
        temperature=temperature,
        google_api_key=GOOGLE_API_KEY,
    )


@st.cache_data(show_spinner=False)
def load_resume_text(pdf_bytes):
    """Extract text straight from the uploaded bytes. Cached by content, so a
    different PDF with the same filename is never served stale text, and no
    copy of the resume is written to the server's disk."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join((page.extract_text() or "") for page in reader.pages).strip()


def search_query_from_job(target_job):
    """A short web-search query: custom roles may be a full job description."""
    first_line = target_job.strip().splitlines()[0] if target_job.strip() else ""
    return first_line[:120]


def search_jobs(query):
    client = TavilyClient(api_key=TAVILY_API_KEY)
    return client.search(query, max_results=8)


def generate_optimized_resume(llm, query):
    prompt = ChatPromptTemplate.from_template(
        """You are a professional resume writer and front-end developer.

Using the candidate's resume details and skill-gap analysis below, generate a complete,
single-file HTML resume page.

Requirements:
- Output ONLY raw HTML (starting with <!DOCTYPE html> or <html>). No markdown, no code fences, no commentary.
- Include inline <style> CSS for a modern, executive, ATS-friendly design.
- Use a white page background (set background on html and body) with dark text, so it prints well.
- Use clean typography, clear section headers, and bullet points.
- Use only real experience, skills, and education found in the details below - never invent job titles, employers, dates, or accomplishments.
- No placeholder text like "Lorem ipsum" or "[Your Name]" - use the candidate's actual details.

CANDIDATE DETAILS AND SKILL GAP ANALYSIS:
{query}
"""
    )
    chain = prompt | llm | StrOutputParser()
    return strip_code_fences(chain.invoke({"query": query}))


JOB_CARD_STYLE_RULES = """Style rules: dark theme. Page background #0A0F0D, cards background #18231C with a
1px #293B2F border and 10px radius, titles #ECFDF5, secondary text #A7B3AC, links #34D399.
Set an explicit text colour on every element."""


def fetch_job_recommendations(llm, profile, location):
    if TAVILY_API_KEY:
        try:
            query = f"Current job openings for {search_query_from_job(profile)} in {location} hiring now"
            search_res = search_jobs(query)
            prompt = ChatPromptTemplate.from_template(
                """You are a job search assistant. Based on these search results:
{search_res}

Format up to 8 real job listings for target role: {profile} in location: {location}.

Output ONLY raw HTML with inline CSS cards (no markdown, no code fences, no commentary). Each card contains:
- Job Title
- Company Name & Location
- Key Snippet / Salary if available
- An "Apply / View Details" link (target="_blank") using the actual URL from the search results.

Only list jobs that appear in the search results; do not invent listings or URLs.
{style_rules}
"""
            )
            chain = prompt | llm | StrOutputParser()
            return strip_code_fences(chain.invoke({
                "search_res": json.dumps(search_res)[:20000],
                "profile": search_query_from_job(profile),
                "location": location,
                "style_rules": JOB_CARD_STYLE_RULES,
            }))
        except Exception as e:
            st.warning(f"Live job search unavailable, showing general guidance instead: {e}")

    # No search key, or search failed: general guidance, clearly not live listings.
    prompt = ChatPromptTemplate.from_template(
        """Create HTML cards describing typical roles, key skill requirements, estimated salary
ranges and job-search tips for:
Role: {profile}
Location: {location}

Begin with a short note that these are general market insights, not live job postings.
Do not invent specific companies or application links.
Output ONLY raw HTML with inline CSS (no markdown, no code fences, no commentary).
{style_rules}
"""
    )
    chain = prompt | llm | StrOutputParser()
    return strip_code_fences(chain.invoke({
        "profile": search_query_from_job(profile),
        "location": location,
        "style_rules": JOB_CARD_STYLE_RULES,
    }))


def build_chain(llm):
    prompt = ChatPromptTemplate.from_template(
        """You are an expert career coach and technical recruiter.

Compare the RESUME below against the TARGET JOB below and produce a skill gap analysis.

RESUME:
{resume_text}

TARGET JOB:
{target_job}

Respond ONLY with valid JSON (no markdown fences, no extra text) in exactly this shape:

{{
  "match_score": <integer 0-100>,
  "matching_skills": ["skill1", "skill2", ...],
  "missing_skills": ["skill1", "skill2", ...],
  "skills_to_add": ["specific skill or experience to add, with a short reason", ...],
  "content_to_remove": ["specific bullet/section/keyword to remove or de-emphasize, with a short reason", ...],
  "keyword_suggestions": ["ATS keyword1", "ATS keyword2", ...],
  "summary": "2-3 sentence overall verdict and top priority action"
}}
"""
    )
    return prompt | llm | StrOutputParser()


def strip_code_fences(text):
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_json_response(raw_text):
    cleaned = strip_code_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fall back to the outermost {...} block if the model added extra text.
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("The model did not return JSON. Try again or pick another model.")
        data = json.loads(match.group(0))
    return normalize_result(data)


def as_str_list(value):
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    return []


def normalize_result(data):
    """Coerce the model's JSON into the types the UI expects."""
    try:
        score = int(round(float(str(data.get("match_score", 0)).strip().rstrip("%"))))
    except (TypeError, ValueError):
        score = 0
    return {
        "match_score": min(max(score, 0), 100),
        "matching_skills": as_str_list(data.get("matching_skills")),
        "missing_skills": as_str_list(data.get("missing_skills")),
        "skills_to_add": as_str_list(data.get("skills_to_add")),
        "content_to_remove": as_str_list(data.get("content_to_remove")),
        "keyword_suggestions": as_str_list(data.get("keyword_suggestions")),
        "summary": str(data.get("summary") or "No summary provided."),
    }


def pills(items, css_class, prefix=""):
    # Escape model output before it goes into raw HTML.
    return "".join(
        f'<span class="badge-pill {css_class}">{prefix}{html.escape(item)}</span>' for item in items
    )


def md_escape(text):
    """Stop model text from being interpreted as markdown/HTML in st.markdown."""
    return re.sub(r"([\\`*_{}\[\]<>#|])", r"\\\1", text)


def with_base_style(page_html, background, color):
    """Give LLM-made HTML a solid background so it stays readable in the dark app."""
    base = (
        f"<style>html,body{{background:{background};color:{color};margin:0;padding:12px;"
        "font-family:Inter,Arial,sans-serif;}</style>"
    )
    return base + page_html


def create_markdown_report(result, target_job):
    report = f"""# 📊 Resume Skill Gap Analysis Report

**Target Role:** {target_job}
**Match Score:** {result["match_score"]}/100

---

## 📌 Executive Summary
{result["summary"]}

---

## ✅ Matching Skills (On the Path)
"""
    report += "".join(f"- {s}\n" for s in result["matching_skills"])
    report += "\n## ⚠️ Missing Skills (Skill Gaps)\n"
    report += "".join(f"- {s}\n" for s in result["missing_skills"])
    report += "\n## 🚀 Recommended Additions & Actions\n"
    report += "".join(f"- {s}\n" for s in result["skills_to_add"])
    report += "\n## ✂️ Content to De-emphasize or Remove\n"
    report += "".join(f"- {s}\n" for s in result["content_to_remove"])
    report += "\n## 🏷️ Essential ATS Keywords\n"
    report += ", ".join(result["keyword_suggestions"]) + "\n"
    return report


# ================== STEP 6: MAIN INPUT FORM ==================

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📄 1. Candidate Resume")
    uploaded_file = st.file_uploader("Upload PDF Resume", type=["pdf"])
    if uploaded_file is not None:
        with st.expander("🔍 Interactive PDF Previewer", expanded=True):
            pdf_viewer(input=uploaded_file.getvalue(), width=450, height=480)

with col2:
    st.subheader("🎯 2. Target Job Role & Criteria")

    job_category = st.selectbox(
        "Target Role Category",
        (
            "Software Engineer / Developer",
            "Data Analyst / Data Scientist",
            "AI / ML Engineer",
            "DevOps / Cloud Engineer",
            "Product / Project Manager",
            "Custom Role",
        ),
    )

    if job_category == "Custom Role":
        target_job = st.text_area(
            "Custom target job title or description",
            height=120,
            placeholder="Put the job title on the first line, then paste the description",
        )
    else:
        target_job = st.text_input("Target Job Title", value=job_category)

    location_input = st.text_input("Preferred Location / Market", value="Remote / Global")

    st.write("")
    analyze_clicked = st.button("🚀 Analyze Gap & Generate Resume Insights", type="primary")


# ================== STEP 7: RUN ANALYSIS LOGIC ==================

if analyze_clicked:
    if not GOOGLE_API_KEY:
        st.error("⚠️ Please enter your Google Gemini API key in the sidebar.")
    elif not uploaded_file:
        st.warning("⚠️ Please upload a PDF resume file to proceed.")
    elif not target_job.strip():
        st.warning("⚠️ Please specify a target job title or role description.")
    else:
        llm = get_llm()

        with st.spinner("⏳ Reading your resume PDF..."):
            try:
                resume_text = load_resume_text(uploaded_file.getvalue())
            except Exception as e:
                resume_text = ""
                st.error(f"Could not read this PDF: {e}")

        if not resume_text:
            st.error(
                "No text could be extracted from this PDF. If it is a scanned image, "
                "export it as a text-based PDF and try again."
            )
        else:
            # Start fresh so results from a previous run never mix with this one.
            st.session_state.update(
                resume_text=resume_text,
                analysis_result=None,
                redrawn_html=None,
                job_code=None,
                analyzed_job=target_job.strip(),
                analyzed_location=location_input.strip(),
            )

            with st.spinner("🧠 Performing AI skill gap analysis..."):
                try:
                    raw_result = build_chain(llm).invoke({
                        "resume_text": resume_text,
                        "target_job": target_job,
                    })
                    st.session_state.analysis_result = parse_json_response(raw_result)
                except Exception as e:
                    st.error(f"Error during AI analysis: {e}")

            if st.session_state.analysis_result:
                with st.spinner("✍️ Crafting ATS-optimized HTML resume..."):
                    try:
                        query_data = json.dumps(st.session_state.analysis_result) + "\n\n" + resume_text
                        st.session_state.redrawn_html = generate_optimized_resume(llm, query_data)
                    except Exception as e:
                        st.warning(f"Could not generate HTML resume: {e}")

                with st.spinner("💼 Fetching market opportunities..."):
                    try:
                        st.session_state.job_code = fetch_job_recommendations(
                            llm, target_job, location_input
                        )
                    except Exception as e:
                        st.warning(f"Could not fetch job recommendations: {e}")

                st.toast("Analysis complete! Check out the results below.", icon="🎉")


# ================== STEP 8: RENDER RESULTS & TAB WORKSPACE ==================

if st.session_state.analysis_result:
    result = st.session_state.analysis_result
    score = result["match_score"]
    analyzed_job = st.session_state.analyzed_job or ""
    analyzed_location = st.session_state.analyzed_location or ""

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Skill Gap & Insights",
        "📝 AI Redrawn Resume",
        "💼 Job Listings & Opportunities",
        "📄 Resume Diagnostics & Data",
    ])

    # ---------------- TAB 1: INSIGHTS ----------------
    with tab1:
        col_score, col_summary = st.columns([1, 2], gap="large")

        with col_score:
            with st.container(border=True, key="card-score"):
                st.markdown("### Match Score")
                score_class = "metric-high" if score >= 75 else ("metric-med" if score >= 50 else "metric-low")
                st.markdown(
                    f'<div class="metric-value {score_class}">{score}<span style="font-size:1.5rem">%</span></div>',
                    unsafe_allow_html=True,
                )
                st.progress(score / 100)
                st.download_button(
                    label="📥 Export Report (.md)",
                    data=create_markdown_report(result, search_query_from_job(analyzed_job)),
                    file_name="resume_skill_gap_analysis.md",
                    mime="text/markdown",
                    help="Download the full analysis report in Markdown format",
                )

        with col_summary:
            with st.container(border=True, key="card-summary"):
                st.markdown("### 📌 Executive Summary")
                st.markdown(md_escape(result["summary"]))

        colA, colB = st.columns(2, gap="large")

        with colA:
            with st.container(border=True, key="card-matching"):
                st.markdown("### ✅ Matching Qualifications")
                if result["matching_skills"]:
                    st.markdown(pills(result["matching_skills"], "badge-match", "✓ "), unsafe_allow_html=True)
                else:
                    st.write("No direct matches identified.")

                st.markdown("### ⚡ Recommended Skills to Add")
                if result["skills_to_add"]:
                    st.markdown("\n".join(f"- {md_escape(i)}" for i in result["skills_to_add"]))
                else:
                    st.write("Nothing specific to add.")

        with colB:
            with st.container(border=True, key="card-missing"):
                st.markdown("### ⚠️ Skill Gaps (Missing)")
                if result["missing_skills"]:
                    st.markdown(pills(result["missing_skills"], "badge-missing", "✗ "), unsafe_allow_html=True)
                else:
                    st.write("No major missing skills noted.")

                st.markdown("### ✂️ Content to De-emphasize")
                if result["content_to_remove"]:
                    st.markdown("\n".join(f"- {md_escape(i)}" for i in result["content_to_remove"]))
                else:
                    st.write("Nothing to remove.")

        with st.container(border=True, key="card-keywords"):
            st.markdown("### 🏷️ Critical ATS Keywords")
            if result["keyword_suggestions"]:
                st.markdown(pills(result["keyword_suggestions"], "badge-keyword"), unsafe_allow_html=True)
            else:
                st.write("No keyword suggestions.")

    # ---------------- TAB 2: AI RESUME GENERATOR ----------------
    with tab2:
        st.markdown("### 📝 AI-Generated Tailored Resume")
        st.caption("Single-file HTML resume tailored to your target position.")

        if st.session_state.redrawn_html:
            st.download_button(
                label="📥 Download HTML Resume",
                data=st.session_state.redrawn_html,
                file_name="optimized_resume.html",
                mime="text/html",
                key="dl_html",
            )
            with st.expander("🔍 Raw HTML code"):
                st.code(st.session_state.redrawn_html, language="html")

            st.components.v1.html(
                with_base_style(st.session_state.redrawn_html, "#FFFFFF", "#1F2937"),
                height=800,
                scrolling=True,
            )
        else:
            st.info("The tailored resume could not be generated for this run.")

    # ---------------- TAB 3: JOB LISTINGS ----------------
    with tab3:
        st.markdown("### 💼 Recommended Roles & Market Opportunities")
        st.caption(
            f"For **{md_escape(search_query_from_job(analyzed_job))}** · {md_escape(analyzed_location)}"
            + ("" if TAVILY_API_KEY else " · general guidance (add a Tavily key for live listings)")
        )

        if st.session_state.job_code:
            st.components.v1.html(
                with_base_style(st.session_state.job_code, "#0A0F0D", "#ECFDF5"),
                height=650,
                scrolling=True,
            )
        else:
            st.info("Job recommendations were not generated for this run.")

    # ---------------- TAB 4: DIAGNOSTICS & RAW DATA ----------------
    with tab4:
        st.markdown("### 📄 Extracted Resume Content & Metrics")

        text = st.session_state.resume_text or ""
        words = len(text.split())
        m1, m2, m3 = st.columns(3)
        m1.metric("Word Count", words)
        m2.metric("Character Count", len(text))
        m3.metric("Estimated Reading Time", f"{max(1, round(words / 200))} min")

        st.divider()
        st.markdown("#### Raw Extracted PDF Text")
        st.code(text, language=None, wrap_lines=True, height=350)
