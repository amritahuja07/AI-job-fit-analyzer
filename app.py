import streamlit as st
from analyzer import compute_match_score, get_gap_analysis

# Must be the first Streamlit call
st.set_page_config(
    page_title="Job Fit Analyzer",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Job Fit Analyzer")
st.caption("Paste your resume and a job description to see how well they match — and how to improve it.")

st.divider()

# Two columns side by side
col1, col2 = st.columns(2)

with col1:
    st.subheader("Your resume")
    resume = st.text_area(
        label="Paste your resume text here",
        height=300,
        placeholder="Paste your resume content...",
        key="resume_input"
    )

with col2:
    st.subheader("Job description")
    job_desc = st.text_area(
        label="Paste the job description here",
        height=300,
        placeholder="Paste the job posting...",
        key="jd_input"
    )

st.divider()

if st.button("Analyse match", type="primary", use_container_width=True):

    if not resume or not job_desc:
        st.warning("Please paste both your resume and a job description.")
    else:
        with st.spinner("Computing semantic similarity..."):
            score = compute_match_score(resume, job_desc)

        pct = int(score * 100)

        st.metric(label="Semantic match score", value=f"{pct}%")
        st.progress(score)

        if pct >= 70:
            st.success("Strong match — your resume aligns well with this role.")
        elif pct >= 45:
            st.warning("Moderate match — some gaps to address.")
        else:
            st.error("Low match — significant keyword and skill gaps.")

        st.divider()

        with st.spinner("Running AI gap analysis..."):
            analysis = get_gap_analysis(resume, job_desc)

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.subheader("Missing keywords")
            for kw in analysis["missing_keywords"]:
                st.markdown(f"- `{kw}`")

        with result_col2:
            st.subheader("Suggested resume bullets")
            for bullet in analysis["improved_bullets"]:
                st.markdown(f"- {bullet}")