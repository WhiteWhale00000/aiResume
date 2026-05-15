import streamlit as st
from pdfminer.high_level import extract_text
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq
import re
import json
from dotenv import load_dotenv
import os
import plotly.graph_objects as go
import plotly.express as px

# Load environment variables
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

# Set Page Config for a wider dashboard look with dark theme
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern styling and dark theme matching the screenshot
st.markdown("""
    <style>
    /* Global style */
    body {
        color: #FFFFFF;
        background-color: #000000;
    }
    .stApp {
        background-color: #000000;
    }
    
    /* Titles and text colors */
    h1, h2, h3, p, div {
        color: #FFFFFF !important;
    }
    
    /* Custom container style for "cards" */
    .css-1r6slb0.e1tz72if3 { /* Streamlit container class */
        background-color: #1E1E1E;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        border: 1px solid #333333;
    }
    
    /* Keyword/Skill tags with counts */
    .keyword-tag {
        display: inline-flex;
        align-items: center;
        padding: 2px 8px;
        background-color: #000000;
        border: 1px solid #555555;
        border-radius: 20px;
        color: #FFFFFF;
        margin: 2px;
        font-size: 0.8rem;
    }
    .keyword-count {
        background-color: #4CAF50; /* Green for count */
        color: white;
        border-radius: 50%;
        padding: 1px 5px;
        margin-left: 5px;
        font-weight: bold;
        font-size: 0.7rem;
    }
    
    /* Metrics numbers */
    div.stMetricValue > div {
        color: #FFFFFF !important;
        font-size: 2rem !important;
    }
    
    /* Progress bars color */
    div.stProgress > div > div > div > div {
        background-color: #4CAF50 !important;
    }
    
    /* Report text in recommendations */
    .recommendation-text {
        font-size: 0.9rem;
        line-height: 1.4;
        color: #CCCCCC;
    }
    </style>
    """, unsafe_allow_html=True)

# Session States
if "form_submitted" not in st.session_state:
    st.session_state.form_submitted = False
if "resume" not in st.session_state:
    st.session_state.resume = ""
if "job_desc" not in st.session_state:
    st.session_state.job_desc = ""

# --- Backend Logic Functions ---

def extract_pdf_text(uploaded_file):
    try:
        extracted_text = extract_text(uploaded_file)
        return extracted_text
    except Exception as e:
        st.error(f"Error extracting text from PDF: {str(e)}")
        return ""

@st.cache_resource # Cache the model for performance
def load_model():
    return SentenceTransformer('sentence-transformers/all-mpnet-base-v2')

def calculate_similarity_bert(text1, text2):
    ats_model = load_model()
    embeddings = ats_model.encode([text1, text2])
    return cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]

def get_full_structured_report(resume, job_desc):
    client = Groq(api_key=api_key)
    
    # Define categories for industry classification
    industry_categories = ["Software Development", "Technology", "E-commerce", "Fintech", "Other"]
    
    # Revised prompt for structured JSON response to power the new dashboard
    prompt = f"""
    You are a professional AI Resume Analyzer. Analyze the candidate's resume and job description to provide a comprehensive analysis report in JSON format.
    You must count every instance of the extracted skills and keywords in the resume text for the tag clouds.
    Classify the resume into the following industry categories: {industry_categories}, with probability scores summing to 1.
    Provide detailed match scores out of 5 for each category: Technical Skills, Soft Skills, Experience, and Education.
    End with concise recommendations.

    CONTEXT:
    Candidate Resume: {resume}
    ---
    Job Description: {job_desc}

    OUTPUT FORMAT (must be a valid JSON object):
    ```json
    {{
      "personal_info": {{
        "name": "Extracted candidate name or null",
        "email": "Extracted email or null",
        "phone": "Extracted phone or null",
        "experience_level": "Concise extracted string, e.g., Senior (5-8 years) or null",
        "education": "Concise extracted top degree and institution, or null"
      }},
      "categorized_skills": {{
        "technical_skills": {{"skill_name": int_count_in_resume}},
        "soft_skills": {{"skill_name": int_count_in_resume}},
        "tools_technologies": {{"tool_name": int_count_in_resume}}
      }},
      "keyword_counts": {{
        "technical_keywords": {{"keyword_name": int_count_in_resume}},
        "soft_skills_keywords": {{"keyword_name": int_count_in_resume}},
        "industry_keywords": {{"keyword_name": int_count_in_resume}}
      }},
      "industry_classification": {{
        "primary": "one of the {industry_categories}",
        "probabilities": {{
          "category_name": float_probability_0_1
        }}
      }},
      "match_scores": {{
        "technical_skills": float_0_5,
        "soft_skills": float_0_5,
        "experience": float_0_5,
        "education": float_0_5
      }},
      "detailed_report_text": "Complete markdown analysis report as required before (with ✅/❌/⚠️).",
      "recommendations_text": "Markdown string of concise suggestions to improve the resume."
    }}
    ```
    """
    
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="llama-3.3-70b-versatile",
        response_format={"type": "json_object"},
    )
    return chat_completion.choices[0].message.content

def parse_json_response(json_string):
    """Aggressively parses JSON from the Groq response, stripping extra text."""
    try:
        # Find the very first '{' and the very last '}' in the AI's response
        start_idx = json_string.find('{')
        end_idx = json_string.rfind('}')
        
        if start_idx != -1 and end_idx != -1:
            # Extract ONLY what is inside the curly braces
            clean_json = json_string[start_idx : end_idx + 1]
            return json.loads(clean_json)
        else:
            raise ValueError("No curly braces found in the response.")
            
    except json.JSONDecodeError as e:
        st.warning("⚠️ The AI provided invalid JSON formatting. Check the debug box below.")
        # This will show you EXACTLY what the AI typed so we can fix it!
        with st.expander("Show Raw AI Output (For Debugging)"):
            st.code(json_string)
        return None
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
        return None

def old_get_report_fallback(resume, job_desc):
    """The original report generation, kept as a fallback."""
    client = Groq(api_key=api_key)
    prompt = f"Analyze the resume... [old prompt structure]... \nResume: {resume}\nJob Description: {job_desc}"
    chat_completion = client.chat.completions.create(messages=[{"role": "user", "content": prompt}], model="llama-3.3-70b-versatile")
    return chat_completion.choices[0].message.content

def extract_scores(text):
    """Extracts X/5 scores from a raw text report."""
    pattern = r'(\d+(?:\.\d+)?)/5'
    matches = re.findall(pattern, text)
    return [float(match) for match in matches]
# --- UI Layout and Components ---

st.title("AI Resume Analyzer 📝")

if not st.session_state.form_submitted:
    with st.container(border=True):
        st.subheader("Start your analysis")
        resume_file = st.file_uploader("Upload Resume (PDF)", type="pdf")
        st.session_state.job_desc = st.text_area("Job Description", placeholder="Job Description...", height=200)
        submitted = st.form_submit_button("Analyze", type="primary") if False else st.button("Analyze", type="primary") # Handle form submit outside form
        
        # Original form logic moved here
        if submitted:
            if st.session_state.job_desc and resume_file:
                with st.spinner("Extracting and Analyzing..."):
                    st.session_state.resume = extract_pdf_text(resume_file)
                    st.session_state.form_submitted = True
                    st.rerun()
            else:
                st.warning("Please upload both documents.")

if st.session_state.form_submitted:
    # 1. Calculations & Backend Calls
    ats_score = calculate_similarity_bert(st.session_state.resume, st.session_state.job_desc)
    
    # Get the complex, structured data
    structured_report = get_full_structured_report(st.session_state.resume, st.session_state.job_desc)
    analysis_data = parse_json_response(structured_report)
    
    # Handle parsing failure (fallback to original simple report)
    if not analysis_data:
        st.warning("Advanced dashboard data failed to parse. Displaying standard report.")
        fallback_report = old_get_report_fallback(st.session_state.resume, st.session_state.job_desc)
        report_scores = extract_scores(fallback_report)
        avg_score = sum(report_scores) / (5*len(report_scores)) if report_scores else 0
        
        col1, col2 = st.columns(2, border=True)
        col1.metric("ATS Similarity Score", f"{int(ats_score * 100)}%")
        col2.metric("AI Quality Score", f"{int(avg_score * 100)}%")
        st.markdown(f"<div style='text-align: left; background-color: #1E1E1E; padding: 10px; border-radius: 10px;'>{fallback_report}</div>", unsafe_allow_html=True)
        st.download_button("Download Report", data=fallback_report, file_name="report.txt")
        st.stop() # Prevent dashboard from showing

    # Calculate average score from structured match scores (if parsing successful)
    match_scores = analysis_data.get('match_scores', {})
    if match_scores:
        avg_score = (sum(match_scores.values()) / (5 * len(match_scores)))
    else:
        avg_score = 0
    
    # --- Top Row: Dashboard Metrics ---
    st.markdown("### Executive Summary")
    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("ATS Match Similarity", f"{int(ats_score * 100)}%")
    m_col2.metric("Overall Resume Quality", f"{int(avg_score * 100)}%")
    m_col3.metric("Analysis Status", "Complete ✅")
    
    st.markdown("---")

    # --- Dashboard Layout: Middle Row (3 cards) ---
    top_col1, top_col2, top_col3 = st.columns([1.2, 1, 1])

    # 1. Parsed Information Card
    with top_col1:
        with st.container(border=True):
            st.subheader("📋 Parsed Information")
            personal_info = analysis_data.get('personal_info', {})
            st.markdown(f"**Name:** {personal_info.get('name', 'N/A')}")
            st.markdown(f"**Email:** {personal_info.get('email', 'N/A')}")
            st.markdown(f"**Phone:** {personal_info.get('phone', 'N/A')}")
            st.markdown(f"**Experience Level:** {personal_info.get('experience_level', 'N/A')}")
            st.markdown(f"**Education:** {personal_info.get('education', 'N/A')}")
            
            # Skills Lists with numeric counts
            st.write("#### Skills Breakdown")
            skills_data = analysis_data.get('categorized_skills', {})
            
            for category, skills in skills_data.items():
                st.markdown(f"**{category.replace('_', ' ').title()}:**")
                skills_tags = ""
                for skill, count in skills.items():
                    skills_tags += f'<span class="keyword-tag">{skill}<span class="keyword-count">{count}</span></span> '
                st.markdown(skills_tags, unsafe_allow_html=True)
                st.write("") # Extra space

    # 2. Keyword Analysis Card
    with top_col2:
        with st.container(border=True):
            st.subheader("🔍 Keyword Analysis")
            keyword_data = analysis_data.get('keyword_counts', {})
            
            for category, keywords in keyword_data.items():
                st.markdown(f"**{category.replace('_', ' ').title()}:**")
                keywords_tags = ""
                # Handle dictionary response {keyword: count}
                if isinstance(keywords, dict):
                    for keyword, count in keywords.items():
                        keywords_tags += f'<span class="keyword-tag">{keyword}<span class="keyword-count">{count}</span></span> '
                # Handle list fallback (no count)
                elif isinstance(keywords, list):
                    for keyword in keywords:
                         keywords_tags += f'<span class="keyword-tag">{keyword}</span> '
                st.markdown(keywords_tags, unsafe_allow_html=True)
                st.write("") # Extra space

    # 3. Industry Sector Classification Card (Donut Chart)
    with top_col3:
        with st.container(border=True):
            st.subheader("🎯 Industry Sector Classification")
            industry_data = analysis_data.get('industry_classification', {})
            probs = industry_data.get('probabilities', {})
            
            if probs:
                # Safety check: clean the data in case the AI returns strings or whole numbers (90 vs 0.9)
                clean_probs = {}
                for k, v in probs.items():
                    try:
                        val = float(v)
                        # Normalize to 0-1 range if the AI returned percentages
                        if val > 1: 
                            val = val / 100.0
                        # Only keep values greater than 1% to keep the chart clean
                        if val > 0.01:
                            clean_probs[k] = val
                    except:
                        continue
                
                if clean_probs:
                    labels = list(clean_probs.keys())
                    values = [v * 100 for v in clean_probs.values()]
                    
                    # Custom colors to perfectly match your screenshot (Teal, Orange, Red, Light Blue)
                    custom_colors = ['#00cc96', '#ffa15a', '#ef553b', '#19d3f3', '#ab63fa']
                    
                    # Plotly Donut Chart
                    fig_donut = go.Figure(go.Pie(
                        labels=labels,
                        values=values,
                        hole=.6,
                        hoverinfo="label+percent",
                        textinfo='percent',
                        marker={'colors': custom_colors}, # FIXED THE ERROR HERE
                        showlegend=True
                    ))
                    fig_donut.update_layout(
                        plot_bgcolor='#1E1E1E',
                        paper_bgcolor='#1E1E1E',
                        font={'color': 'white'},
                        margin=dict(t=10, b=10, l=0, r=0),
                        height=250
                    )
                    st.plotly_chart(fig_donut, use_container_width=True)
                    
                    # Show list below chart with progress bars
                    st.write("#### Matching Sectors")
                    sorted_valid = sorted(clean_probs.items(), key=lambda item: item[1], reverse=True)
                    for category, probability in sorted_valid:
                        st.write(category)
                        st.progress(probability)
                        st.markdown(f"<div style='text-align: right; font-size: 0.8rem; margin-top: -15px;'>{int(probability * 100)}%</div>", unsafe_allow_html=True)
                else:
                     st.info("Sector values were too low to chart.")
            else:
                st.info("No industry classification data returned by AI.")

    # --- Dashboard Layout: Bottom Row (2 columns) ---
    st.write("---")
    bot_col1, bot_col2 = st.columns([2, 1])

    # 1. Skills Gap Analysis Card (Bar Chart comparing categories)
    with bot_col1:
        with st.container(border=True):
            st.subheader("📊 Resume Match for JD Requirements")
            
            if match_scores:
                # Simple horizontal bar chart comparing the major categories
                categories = ["Tech Skills", "Soft Skills", "Experience", "Education"][:len(match_scores)]
                fig_bar = px.bar(x=categories, y=list(match_scores.values()), labels={'x':'Category', 'y':'Score (Out of 5)'},
                                 color=list(match_scores.values()), color_continuous_scale='Viridis', orientation='v')
                fig_bar.update_layout(
                    yaxis_range=[0,5],
                    plot_bgcolor='#1E1E1E',
                    paper_bgcolor='#1E1E1E',
                    font={'color': 'white'}
                )
                st.plotly_chart(fig_bar, use_container_width=True)
                st.info("Matches are calculated from the detailed report, not an exhaustive count.")
            else:
                st.write("No match score data available for comparison.")

    # 2. Recommendations Card
    with bot_col2:
        with st.container(border=True):
            st.subheader("💡 Key Recommendations")
            recs_text = analysis_data.get('recommendations_text', '')
            st.markdown(f'<div class="recommendation-text">{recs_text}</div>', unsafe_allow_html=True)

    # Replicate actions at the bottom
    col_actions = st.columns(3)
    col_actions[1].download_button("Download Full Report (Txt)", data=analysis_data.get('detailed_report_text',''), file_name="ai_analysis_report.txt")
    if col_actions[2].button("Analyze New Resume"):
        st.session_state.form_submitted = False
        st.rerun()

    # Original full report download, just in case
    # st.download_button(label="Download Full Report (Original Style)", data=fallback_report if not analysis_data else analysis_data['detailed_report_text'], file_name="report.txt", icon=":material/download:")