import streamlit as st
import os
import json
import re
import pandas as pd
import time
from dotenv import load_dotenv
from google import genai
from scraper import run_scraper
from index import PaperIndex
from agent import DeepResearchAgent, AgentConfig

# Page Config
st.set_page_config(
    page_title="Deep Research Agent Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for Premium Aesthetics
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-title {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #FF4B4B 0%, #FF8F8F 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        font-size: 1.2rem;
        color: #888888;
        margin-bottom: 2rem;
    }
    
    .trace-card {
        border-radius: 10px;
        background-color: #1e1e24;
        padding: 1.5rem;
        border-left: 5px solid #FF4B4B;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Load Env
load_dotenv()

# Initialize Session State
if 'corpus' not in st.session_state:
    st.session_state.corpus = None
if 'index' not in st.session_state:
    st.session_state.index = None
if 'agent' not in st.session_state:
    st.session_state.agent = None

st.markdown('<h1 class="main-title">🔬 Agentic Deep Research System</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AIMS DTU Research Intern Assignment 2026</p>', unsafe_allow_html=True)

# Sidebar Configuration
st.sidebar.header("🔑 Authentication")
api_key = st.sidebar.text_input("Gemini API Key", value=os.getenv("GEMINI_API_KEY", ""), type="password")

st.sidebar.header("⚙️ Agent Architecture Settings")
use_planner = st.sidebar.toggle("Enable Planner", value=True, help="Decomposes main query into sub-queries.")
use_reflector = st.sidebar.toggle("Enable Reflector", value=True, help="Decides if retrieval is sufficient or repeats search.")
use_verifier = st.sidebar.toggle("Enable Citation Verifier", value=True, help="Verifies if citations match source text.")
use_hybrid = st.sidebar.toggle("Enable Hybrid Retrieval (BM25 + Dense)", value=True, help="Combines lexical and semantic search.")
use_semantic = st.sidebar.toggle("Enable Semantic Search (Dense)", value=True, help="If disabled, uses pure lexical search.")

# Initialize Client & Index
client = None
if api_key:
    client = genai.Client(api_key=api_key)

# Tabs
tab_search, tab_ablation, tab_corpus = st.tabs(["🔍 Interactive Trace Search", "📊 Ablation Analysis", "📚 Corpus Browser"])

# Helper to load data
def load_system():
    if not os.path.exists("corpus.json"):
        with st.spinner("Scraping corpus from arXiv API (Jan 2024 - Apr 2026)..."):
            run_scraper(limit_pdfs=5)
            
    if st.session_state.index is None:
        with st.spinner("Building Retrieval Index (Lexical & Semantic)..."):
            index = PaperIndex(gemini_client=client)
            index.build_index("corpus.json")
            st.session_state.index = index
            st.session_state.agent = DeepResearchAgent(index, gemini_client=client)

# TAB 1: Interactive Trace Search
with tab_search:
    st.header("Search & Trace Agent Reasoning")
    query = st.text_input("Enter your research question:", "Compare reasoning loops of ReAct and Reflexion frameworks.")
    
    if st.button("Run Deep Research", type="primary"):
        load_system()
        
        agent = st.session_state.agent
        agent.llm.client = client # Update client key dynamically
        st.session_state.index.client = client
        
        # Configure
        config = AgentConfig(
            use_planner=use_planner,
            use_reflector=use_reflector,
            use_verifier=use_verifier,
            use_hybrid=use_hybrid,
            use_semantic=use_semantic
        )
        
        # Streamlit status log
        status_container = st.container()
        
        with st.status("Agent working... Click to expand trace", expanded=True) as status:
            agent.run_research(query, config)
            
            # Show Trace live
            for step in agent.trace:
                step_name = step['step']
                data = step['data']
                
                if step_name == "START":
                    st.write("🚀 Starting research pipeline...")
                elif step_name == "PLAN":
                    st.write("📋 **Planner** decomposed query into:")
                    for sq in data['sub_questions']:
                        st.markdown(f"- `{sq}`")
                elif step_name == "PLAN_SKIPPED":
                    st.write("⚠️ Planner disabled. Using raw query.")
                elif step_name == "RETRIEVAL":
                    st.write(f"📥 **Retriever** fetched `{data['num_chunks']}` relevant chunks from papers:")
                    papers = {c['paper'] for c in data['chunks']}
                    for p in papers:
                        st.markdown(f"- [arXiv:{p}](https://arxiv.org/abs/{p})")
                elif step_name.startswith("REFLECTION_ROUND"):
                    suff = "Sufficient evidence found." if data['sufficient'] else f"Insufficient evidence. Searching again with: `{data['new_query']}`"
                    st.write(f"🤔 **Reflector (Round {step_name[-1]}):** {suff}")
                elif step_name == "SYNTHESIS":
                    st.write("✍️ **Synthesizer** generating response...")
                elif step_name == "VERIFICATION":
                    st.write("🛡️ **Citation Verifier** checking citations against sources...")
            
            status.update(label="Deep Research Finished!", state="complete")
            
        # Display Final Answer
        st.subheader("📝 Final Synthesized Answer")
        # Format citations as clickable links
        answer = agent.trace[-1]['data']['preview'] if len(agent.trace) > 0 else "Error running search."
        if 'final_answer' in locals() or 'final_answer' in globals():
            pass
        else:
            final_answer = answer
            
        # Search for arXiv IDs in text and replace with markdown links
        formatted_answer = re.sub(
            r'\[arXiv:([^\]\s]+)\]', 
            r'[[arXiv:\1](https://arxiv.org/abs/\1)]', 
            final_answer
        )
        st.markdown(formatted_answer)
        
        # Display Stats
        st.subheader("📊 Execution Stats")
        col1, col2 = st.columns(2)
        col1.metric("LLM Tool Calls", agent.llm.tool_call_count)
        col2.metric("Total Latency", f"{agent.llm.total_latency:.2f} s")

# TAB 2: Ablation Analysis
with tab_ablation:
    st.header("Comparative Ablation Table")
    st.markdown("This tab displays evaluation statistics comparing the full agent, the baseline model, and single-component ablations.")
    
    if os.path.exists("ablation_results.csv"):
        df = pd.read_csv("ablation_results.csv")
        st.dataframe(df.style.highlight_max(axis=0, color='#FF8F8F', subset=['Accuracy', 'Faithfulness', 'Citation Precision', 'Citation Recall'])
                            .highlight_min(axis=0, color='#FF8F8F', subset=['Latency (s)', 'Tool Calls']))
        
        # Visual charts
        st.subheader("Performance Metrics Visualization")
        col1, col2 = st.columns(2)
        
        with col1:
            st.bar_chart(df.set_index('Configuration')[['Accuracy', 'Faithfulness']])
        with col2:
            st.bar_chart(df.set_index('Configuration')[['Citation Precision', 'Citation Recall']])
    else:
        st.info("No ablation results found. Run evaluation script `reproduce.py` first to generate statistics.")
        if st.button("Run Fast Ablation Benchmark (5 Questions)"):
            load_system()
            from evaluate import run_evaluation
            agent = st.session_state.agent
            agent.llm.client = client
            df = run_evaluation(agent, client=client, max_questions=5)
            df.to_csv("ablation_results.csv", index=False)
            st.rerun()

# TAB 3: Corpus Browser
with tab_corpus:
    st.header("Corpus Explorer")
    
    if os.path.exists("corpus.json"):
        with open("corpus.json", 'r', encoding='utf-8') as f:
            corpus = json.load(f)
            
        st.write(f"Total papers in local corpus: `{len(corpus)}`")
        
        search_term = st.text_input("Filter papers by title/abstract keyword:")
        filtered_corpus = [
            p for p in corpus 
            if search_term.lower() in p['title'].lower() or search_term.lower() in p['abstract'].lower()
        ]
        
        for paper in filtered_corpus[:20]:
            with st.expander(f"📄 {paper['title']}"):
                st.markdown(f"**Authors:** {', '.join(paper['authors'])}")
                st.markdown(f"**Published Date:** {paper['published']}")
                st.markdown(f"**Categories:** {paper['primary_category']}")
                st.markdown(f"**Abstract:** {paper['abstract']}")
                st.markdown(f"[View arXiv Page](https://arxiv.org/abs/{paper['id']})")
    else:
        st.info("Corpus is empty. Build it before browsing papers.")
        if st.button("Build Corpus"):
            with st.spinner("Scraping corpus from arXiv API (Jan 2024 - Apr 2026)..."):
                run_scraper(limit_pdfs=5)
            st.rerun()
