"""
DocuMind - Chat with Documents
AI-Powered Document Intelligence for Students, Researchers, and Professionals.
Upload PDFs, ask questions with exact citations, summarize, and extract information.
"""

import io
import os
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

# Add current directory to path
sys.path.append(str(Path(__file__).resolve().parent))

from src.document_parser import parse_document, ParsedDocument
from src.rag_engine import RAGEngine
from src.llm_client import LLMClient, ROLE_SYSTEM_PROMPTS
from src.summarizer import DocumentSummarizer
from src.extractor import InformationExtractor
from src.study_tools import StudyTools, Flashcard, QuizQuestion

# Streamlit Page Config
st.set_page_config(
    page_title="DocuMind - Chat with Documents",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    /* Global accents */
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #3b82f6 0%, #8b5cf6 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #64748b;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .badge-role {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 8px;
    }
    .badge-student { background-color: #dbeafe; color: #1e40af; border: 1px solid #bfdbfe; }
    .badge-researcher { background-color: #f3e8ff; color: #6b21a8; border: 1px solid #e9d5ff; }
    .badge-pro { background-color: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 18px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .citation-tag {
        background-color: #eff6ff;
        border: 1px solid #bfdbfe;
        color: #1d4ed8;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
        margin-top: 6px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 16px;
        border-radius: 8px 8px 0 0;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session State
if "documents" not in st.session_state:
    st.session_state.documents = []  # List of ParsedDocument
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = RAGEngine()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "selected_doc_index" not in st.session_state:
    st.session_state.selected_doc_index = 0
if "quiz_state" not in st.session_state:
    st.session_state.quiz_state = {}
if "flashcard_index" not in st.session_state:
    st.session_state.flashcard_index = 0
if "flashcard_flipped" not in st.session_state:
    st.session_state.flashcard_flipped = False


# Sidebar Controls
with st.sidebar:
    st.image("https://api.iconify.design/lucide:file-text.svg?color=%233b82f6", width=42)
    st.title("DocuMind Settings")
    st.caption("AI-Powered Document Workspace")

    # Role Selector (Target Audiences)
    st.subheader("🎯 Workspace Persona")
    role = st.selectbox(
        "Tailor experience for:",
        ["🎓 Student", "🔬 Researcher", "💼 Professional"],
        index=0,
        help="Customizes prompt suggestions, summary formats, and AI reasoning persona."
    )
    role_key = "student" if "Student" in role else "researcher" if "Researcher" in role else "professional"

    st.divider()

    # AI Model & Key Configuration
    st.subheader("⚙️ AI Model Configuration")
    provider = st.selectbox(
        "Provider",
        ["Google Gemini", "OpenAI / Groq / Local", "Offline / Local Engine (No Key)"],
        index=0
    )

    api_key = ""
    model_name = "gemini-2.5-flash"
    base_url = None

    if provider == "Google Gemini":
        api_key = st.text_input(
            "Gemini API Key",
            value=os.getenv("GEMINI_API_KEY", ""),
            type="password",
            help="Get a free Gemini API key from Google AI Studio (ai.google.dev)."
        )
        model_name = st.selectbox("Gemini Model", ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"])
        client_provider = "gemini"
    elif provider == "OpenAI / Groq / Local":
        provider_choice = st.selectbox("Service", ["OpenAI", "Groq", "Ollama (Local)"])
        api_key = st.text_input("API Key", value=os.getenv("OPENAI_API_KEY", ""), type="password")
        if provider_choice == "Groq":
            client_provider = "groq"
            model_name = st.text_input("Groq Model", value="llama-3.3-70b-versatile")
        elif provider_choice == "Ollama (Local)":
            client_provider = "ollama"
            base_url = st.text_input("Ollama URL", value="http://localhost:11434/v1")
            model_name = st.text_input("Ollama Model", value="llama3")
        else:
            client_provider = "openai"
            model_name = st.selectbox("OpenAI Model", ["gpt-4o-mini", "gpt-4o"])
    else:
        client_provider = "local"
        st.info("💡 **Local Mode Active**: Zero-cost offline operation using TF-IDF vector search and extractive heuristic summarizer. No API key needed!")

    # Instantiate LLM Client
    llm_client = LLMClient(
        provider=client_provider,
        api_key=api_key,
        model_name=model_name,
        base_url=base_url
    )

    if llm_client.is_available():
        st.success(f"🟢 Connected: {client_provider.capitalize()} ({model_name})")
    elif client_provider == "local":
        st.success("🟢 Ready: Local Hybrid Search Engine")
    else:
        st.warning("⚠️ Enter an API key above, or select 'Offline / Local Engine' to run with zero setup.")

    st.divider()

    # Quick Sample Document Loader
    st.subheader("📁 Test with Sample Docs")
    sample_choice = st.selectbox(
        "Load demo document:",
        ["None", "🎓 Student Lecture Notes (C++ & OOP)", "🔬 Research Paper (Attention in Deep Learning)", "💼 Corporate SaaS Agreement & SLA"]
    )
    if st.button("Load Sample Document"):
        sample_map = {
            "🎓 Student Lecture Notes (C++ & OOP)": ("sample_docs/student_lecture_notes.txt", "CS201_OOP_Lecture_Notes.txt"),
            "🔬 Research Paper (Attention in Deep Learning)": ("sample_docs/ai_research_paper.txt", "Attention_Architecture_Research.txt"),
            "💼 Corporate SaaS Agreement & SLA": ("sample_docs/corporate_policy_agreement.txt", "DocuMind_Enterprise_SLA_Agreement.txt")
        }
        if sample_choice in sample_map:
            path_str, s_name = sample_map[sample_choice]
            f_path = Path(__file__).resolve().parent / path_str
            if f_path.exists():
                doc = parse_document(f_path, filename=s_name)
                # Avoid duplicate
                if not any(d.filename == s_name for d in st.session_state.documents):
                    st.session_state.documents.append(doc)
                    st.session_state.rag_engine.index_documents(st.session_state.documents)
                    st.success(f"Loaded '{s_name}'!")
                    st.rerun()

    # Document Manager
    if st.session_state.documents:
        st.divider()
        st.subheader("📚 Loaded Documents")
        doc_names = [f"📄 {d.filename} ({d.total_pages}p)" for d in st.session_state.documents]
        selected_idx = st.selectbox("Active Focus Document:", range(len(doc_names)), format_func=lambda i: doc_names[i])
        st.session_state.selected_doc_index = selected_idx

        if st.button("🗑️ Clear All Documents"):
            st.session_state.documents = []
            st.session_state.chat_history = []
            st.session_state.rag_engine = RAGEngine()
            st.rerun()


# Main View Header
col_header_left, col_header_right = st.columns([3, 1])
with col_header_left:
    st.markdown('<div class="main-header">DocuMind</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Chat with documents, extract structured intelligence, and generate tailored study & executive summaries.</div>', unsafe_allow_html=True)

with col_header_right:
    badge_class = f"badge-{role_key}"
    st.markdown(f'<div style="text-align:right; margin-top:10px;"><span class="badge-role {badge_class}">Active Persona: {role}</span></div>', unsafe_allow_html=True)


# File Uploader Bar
uploaded_files = st.file_uploader(
    "📤 Upload PDF, DOCX, or TXT documents",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True,
    help="Upload academic papers, lecture notes, textbook chapters, or corporate reports."
)

if uploaded_files:
    new_docs = False
    for file in uploaded_files:
        if not any(d.filename == file.name for d in st.session_state.documents):
            with st.spinner(f"Parsing & indexing '{file.name}'..."):
                file_bytes = file.read()
                doc = parse_document(file_bytes, filename=file.name)
                st.session_state.documents.append(doc)
                new_docs = True
    if new_docs:
        st.session_state.rag_engine.index_documents(st.session_state.documents)
        st.success(f"Indexed {len(st.session_state.documents)} document(s) successfully!")
        st.rerun()


# Document Overview Cards
if st.session_state.documents:
    active_doc = st.session_state.documents[st.session_state.selected_doc_index]
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.markdown(f'<div class="metric-card"><small>CURRENT DOCUMENT</small><br><b>{active_doc.filename}</b></div>', unsafe_allow_html=True)
    with col_m2:
        st.markdown(f'<div class="metric-card"><small>TOTAL PAGES</small><br><b>{active_doc.total_pages}</b></div>', unsafe_allow_html=True)
    with col_m3:
        st.markdown(f'<div class="metric-card"><small>WORD COUNT</small><br><b>{active_doc.total_words:,}</b></div>', unsafe_allow_html=True)
    with col_m4:
        st.markdown(f'<div class="metric-card"><small>EST. READING TIME</small><br><b>{active_doc.reading_time_minutes} min</b></div>', unsafe_allow_html=True)

    st.write("")

    # Feature Tabs
    tab_chat, tab_summarize, tab_extract, tab_study, tab_inspect = st.tabs([
        "💬 Chat & Ask",
        "📝 Smart Summarizer",
        "🔍 Extract & Insights",
        "🎓 Study & Flashcards",
        "📊 Document Inspector"
    ])

    # ==========================================
    # TAB 1: CHAT WITH DOCUMENTS
    # ==========================================
    with tab_chat:
        col_chat_main, col_chat_side = st.columns([3, 1])

        with col_chat_side:
            st.markdown("#### 💡 Quick Prompts")
            prompt_chips = {
                "student": [
                    "What are the 3 main takeaways from this text?",
                    "Explain the most complex concept simply with an analogy.",
                    "Generate 3 practice exam questions based on this document.",
                    "Define all technical terms mentioned."
                ],
                "researcher": [
                    "What is the core methodology and hypothesis?",
                    "What are the documented limitations or assumptions?",
                    "Summarize experimental results and benchmarks.",
                    "Extract all cited formulas and baseline comparisons."
                ],
                "professional": [
                    "Provide a BLUF executive summary of this document.",
                    "What are the contractual risks, liabilities, and obligations?",
                    "List all deadlines, deliverables, and financial amounts.",
                    "Outline recommended action items for stakeholders."
                ]
            }.get(role_key, [])

            for chip in prompt_chips:
                if st.button(chip, key=f"chip_{chip[:15]}", use_container_width=True):
                    st.session_state.chat_history.append({"role": "user", "content": chip})
                    # Process response
                    with st.spinner("Analyzing document..."):
                        search_results = st.session_state.rag_engine.search(chip, top_k=4)
                        if llm_client.is_available():
                            context, citations = st.session_state.rag_engine.build_context(search_results)
                            sys_inst = ROLE_SYSTEM_PROMPTS.get(role_key, ROLE_SYSTEM_PROMPTS["student"])
                            full_prompt = (
                                f"You are answering a question based strictly on the provided document excerpts.\n"
                                f"If the excerpts do not contain the answer, state what is available and clarify.\n"
                                f"Always cite the document name and page number when referencing facts.\n\n"
                                f"=== DOCUMENT EXCERPTS ===\n{context}\n\n"
                                f"=== USER QUESTION ===\n{chip}"
                            )
                            ans = llm_client.generate(full_prompt, system_instruction=sys_inst)
                        else:
                            res_dict = st.session_state.rag_engine.offline_extractive_answer(chip, search_results)
                            ans = res_dict["answer"]
                            citations = res_dict["citations"]

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": ans,
                            "citations": citations
                        })
                    st.rerun()

            if st.session_state.chat_history:
                if st.button("🧹 Clear Chat History", use_container_width=True):
                    st.session_state.chat_history = []
                    st.rerun()

        with col_chat_main:
            # Render chat history
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if "citations" in msg and msg["citations"]:
                        with st.expander(f"📍 View Citations ({len(msg['citations'])} sources)"):
                            for c in msg["citations"]:
                                st.markdown(f"**{c['document']} - Page {c['page']}** *(Relevance Score: {c.get('score', 'N/A')})*")
                                st.caption(f"> \"{c['excerpt']}\"")

            user_query = st.chat_input("Ask any question about your document(s)...")
            if user_query:
                st.session_state.chat_history.append({"role": "user", "content": user_query})
                with st.chat_message("user"):
                    st.markdown(user_query)

                with st.chat_message("assistant"):
                    with st.spinner("DocuMind is retrieving facts and reasoning..."):
                        search_results = st.session_state.rag_engine.search(user_query, top_k=4)
                        if llm_client.is_available():
                            context, citations = st.session_state.rag_engine.build_context(search_results)
                            sys_inst = ROLE_SYSTEM_PROMPTS.get(role_key, ROLE_SYSTEM_PROMPTS["student"])
                            full_prompt = (
                                f"You are answering a user's question based strictly on the provided document excerpts.\n"
                                f"Always mention the exact document title and page number for every key point.\n\n"
                                f"=== DOCUMENT EXCERPTS ===\n{context}\n\n"
                                f"=== USER QUESTION ===\n{user_query}"
                            )
                            response_text = llm_client.generate(full_prompt, system_instruction=sys_inst)
                        else:
                            res_dict = st.session_state.rag_engine.offline_extractive_answer(user_query, search_results)
                            response_text = res_dict["answer"]
                            citations = res_dict["citations"]

                        st.markdown(response_text)
                        if citations:
                            with st.expander(f"📍 View Citations ({len(citations)} sources)"):
                                for c in citations:
                                    st.markdown(f"**{c['document']} - Page {c['page']}**")
                                    st.caption(f"> \"{c['excerpt']}\"")

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": response_text,
                            "citations": citations
                        })

    # ==========================================
    # TAB 2: SMART SUMMARIZER
    # ==========================================
    with tab_summarize:
        col_s_left, col_s_right = st.columns([1, 2])
        summarizer = DocumentSummarizer(llm_client=llm_client)

        with col_s_left:
            st.markdown("#### 🎯 Summary Configuration")
            sum_persona = st.selectbox(
                "Summary Mode",
                ["executive", "academic", "student", "tldr", "section_by_section"],
                format_func=lambda x: {
                    "executive": "📊 Executive Briefing (BLUF, Risks, Decisions)",
                    "academic": "🔬 Academic & Research Synthesis",
                    "student": "🎓 Comprehensive Study Guide",
                    "tldr": "⚡ 60-Second Quick Highlights",
                    "section_by_section": "📖 Section-by-Section Chronological Digest"
                }.get(x, x),
                index=0 if role_key == "professional" else 1 if role_key == "researcher" else 2
            )
            sum_length = st.select_slider(
                "Summary Detail Level",
                options=["concise", "balanced", "detailed"],
                value="balanced"
            )

            btn_summarize = st.button("🚀 Generate Summary", type="primary", use_container_width=True)

        with col_s_right:
            if btn_summarize or "last_summary" in st.session_state:
                if btn_summarize:
                    with st.spinner("Synthesizing document intelligence..."):
                        result = summarizer.summarize(active_doc, persona=sum_persona, length=sum_length)
                        st.session_state.last_summary = result

                summary_data = st.session_state.last_summary
                st.caption(f"Engine: {summary_data.get('mode', 'DocuMind Engine')}")
                st.markdown(summary_data["content"])

                # Download Options
                st.download_button(
                    "📥 Export Summary (Markdown)",
                    data=summary_data["content"],
                    file_name=f"{active_doc.filename}_summary.md",
                    mime="text/markdown"
                )

    # ==========================================
    # TAB 3: EXTRACT & INSIGHTS
    # ==========================================
    with tab_extract:
        extractor = InformationExtractor(llm_client=llm_client)
        subtab_tables, subtab_entities, subtab_actions, subtab_glossary = st.tabs([
            "📊 Data Tables & CSV",
            "🏷️ Entities, Dates & Metrics",
            "✅ Action Items & Tasks",
            "📖 Technical Glossary"
        ])

        with subtab_tables:
            st.markdown("#### 📊 Extracted Tables")
            st.caption("Auto-detected tabular data converted into interactive spreadsheets with 1-click CSV/JSON export.")
            tables = extractor.extract_tables(active_doc)
            if tables:
                for t in tables:
                    st.markdown(f"**Table #{t['table_id']}** *(Source: Page {t['page']})*")
                    st.dataframe(t["df"], use_container_width=True)
                    col_dl1, col_dl2 = st.columns([1, 4])
                    with col_dl1:
                        st.download_button(
                            f"⬇️ Download CSV (#{t['table_id']})",
                            data=t["csv"],
                            file_name=f"{active_doc.filename}_table_{t['table_id']}.csv",
                            mime="text/csv",
                            key=f"dl_csv_{t['table_id']}"
                        )
                    st.divider()
            else:
                st.info("No native tables detected in this document. Tables will appear here when present.")

        with subtab_entities:
            st.markdown("#### 🏷️ Key Facts & Entities")
            entities = extractor.extract_entities(active_doc)
            col_e1, col_e2 = st.columns(2)
            with col_e1:
                st.markdown("##### 📅 Dates & Deadlines")
                if entities["dates"]:
                    df_dates = pd.DataFrame(entities["dates"])
                    st.dataframe(df_dates, use_container_width=True)
                else:
                    st.write("No dates detected.")

                st.markdown("##### ✉️ Contact Emails")
                if entities["emails"]:
                    st.dataframe(pd.DataFrame(entities["emails"]), use_container_width=True)
                else:
                    st.write("No emails detected.")

            with col_e2:
                st.markdown("##### 📈 Metrics, Currency & Percentages")
                if entities["metrics"]:
                    st.dataframe(pd.DataFrame(entities["metrics"]), use_container_width=True)
                else:
                    st.write("No metrics detected.")

                st.markdown("##### 🌐 URLs & Links")
                if entities["urls"]:
                    st.dataframe(pd.DataFrame(entities["urls"]), use_container_width=True)
                else:
                    st.write("No URLs detected.")

        with subtab_actions:
            st.markdown("#### ✅ Action Items & Requirements")
            st.caption("Tasks, deliverables, and compliance obligations identified in the text.")
            actions = extractor.extract_action_items(active_doc)
            if actions:
                df_actions = pd.DataFrame(actions)
                st.dataframe(df_actions, use_container_width=True)
                st.download_button(
                    "⬇️ Export Action Plan (CSV)",
                    data=df_actions.to_csv(index=False),
                    file_name=f"{active_doc.filename}_action_items.csv",
                    mime="text/csv"
                )
            else:
                st.info("No explicit action items detected in this document.")

        with subtab_glossary:
            st.markdown("#### 📖 Technical Glossary & Definitions")
            st.caption("Key concepts, domain vocabulary, and technical terms explained.")
            glossary = extractor.extract_glossary(active_doc)
            if glossary:
                df_glossary = pd.DataFrame(glossary)
                st.dataframe(df_glossary, use_container_width=True)
                st.download_button(
                    "⬇️ Export Glossary (CSV)",
                    data=df_glossary.to_csv(index=False),
                    file_name=f"{active_doc.filename}_glossary.csv",
                    mime="text/csv"
                )
            else:
                st.info("No definitions identified. Use the Chat tab to ask for specific definitions.")

    # ==========================================
    # TAB 4: STUDY TOOLS & FLASHCARDS
    # ==========================================
    with tab_study:
        study = StudyTools(llm_client=llm_client)
        col_st_left, col_st_right = st.columns([1, 1])

        with col_st_left:
            st.markdown("#### 📇 Active Recall Flashcards")
            st.caption("Perfect for students reviewing lecture notes or researchers memorizing core methodologies.")
            if "flashcards" not in st.session_state or st.button("🔄 Generate Flashcards"):
                with st.spinner("Generating study flashcards..."):
                    st.session_state.flashcards = study.generate_flashcards(active_doc, num_cards=8)
                    st.session_state.flashcard_index = 0
                    st.session_state.flashcard_flipped = False

            flashcards = st.session_state.get("flashcards", [])
            if flashcards:
                current_card = flashcards[st.session_state.flashcard_index]

                # Flashcard UI
                card_col1, card_col2, card_col3 = st.columns([1, 3, 1])
                with card_col2:
                    card_content = current_card.back if st.session_state.flashcard_flipped else current_card.front
                    card_label = "💡 ANSWER / DEFINITION" if st.session_state.flashcard_flipped else "❓ QUESTION / TERM"
                    bg_color = "#f0fdf4" if st.session_state.flashcard_flipped else "#eff6ff"
                    border_color = "#86efac" if st.session_state.flashcard_flipped else "#93c5fd"

                    st.markdown(f"""
                    <div style="background-color:{bg_color}; border:2px solid {border_color}; border-radius:12px; padding:24px; min-height:160px; text-align:center; box-shadow:0 4px 6px rgba(0,0,0,0.05); margin-bottom:12px;">
                        <span style="font-size:0.8rem; font-weight:700; color:#64748b; letter-spacing:1px;">{card_label}</span><br><br>
                        <span style="font-size:1.15rem; font-weight:600; color:#1e293b;">{card_content}</span><br><br>
                        <span style="font-size:0.75rem; color:#64748b;">Source: Page {current_card.page} | Category: {current_card.category}</span>
                    </div>
                    """, unsafe_allow_html=True)

                    btn_c1, btn_c2, btn_c3 = st.columns(3)
                    with btn_c1:
                        if st.button("⬅️ Previous", disabled=(st.session_state.flashcard_index == 0)):
                            st.session_state.flashcard_index -= 1
                            st.session_state.flashcard_flipped = False
                            st.rerun()
                    with btn_c2:
                        flip_label = "Flip to Front" if st.session_state.flashcard_flipped else "Flip to Back 🔄"
                        if st.button(flip_label, type="secondary"):
                            st.session_state.flashcard_flipped = not st.session_state.flashcard_flipped
                            st.rerun()
                    with btn_c3:
                        if st.button("Next ➡️", disabled=(st.session_state.flashcard_index >= len(flashcards) - 1)):
                            st.session_state.flashcard_index += 1
                            st.session_state.flashcard_flipped = False
                            st.rerun()

                    st.caption(f"Card {st.session_state.flashcard_index + 1} of {len(flashcards)}")

                    # Export to Anki CSV
                    csv_data = study.export_flashcards_csv(flashcards)
                    st.download_button(
                        "📥 Export Flashcards (Anki / CSV)",
                        data=csv_data,
                        file_name=f"{active_doc.filename}_flashcards.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        with col_st_right:
            st.markdown("#### 🎯 Interactive Practice Quiz")
            st.caption("Test comprehension with instant feedback and answer explanations.")
            if "quiz_questions" not in st.session_state or st.button("🔄 Generate New Quiz"):
                with st.spinner("Generating quiz questions..."):
                    st.session_state.quiz_questions = study.generate_quiz(active_doc, num_questions=4)
                    st.session_state.quiz_answers = {}

            quiz_list = st.session_state.get("quiz_questions", [])
            for q in quiz_list:
                st.markdown(f"**Q{q.id}: {q.question}** *(Source: Page {q.page})*")
                user_choice = st.radio(
                    f"Select answer for Q{q.id}:",
                    options=q.options,
                    key=f"quiz_opt_{q.id}",
                    label_visibility="collapsed"
                )
                if user_choice:
                    chosen_idx = q.options.index(user_choice)
                    if chosen_idx == q.correct_option_index:
                        st.success(f"✅ Correct! {q.explanation}")
                    else:
                        st.error(f"❌ Not quite. Correct answer: **{q.options[q.correct_option_index]}**\n\n*{q.explanation}*")
                st.divider()

    # ==========================================
    # TAB 5: DOCUMENT INSPECTOR
    # ==========================================
    with tab_inspect:
        st.markdown("#### 📊 Document Explorer & Page Viewer")
        col_p1, col_p2 = st.columns([1, 3])
        with col_p1:
            page_choice = st.number_input("Jump to Page", min_value=1, max_value=active_doc.total_pages, value=1)
            active_page = active_doc.pages[page_choice - 1]
            st.markdown(f"**Page:** {active_page.page_number} / {active_doc.total_pages}")
            st.markdown(f"**Word Count:** {active_page.word_count}")
            if active_doc.metadata:
                st.markdown("**Metadata:**")
                for k, v in active_doc.metadata.items():
                    if v:
                        st.caption(f"- **{k.capitalize()}**: {v}")
        with col_p2:
            st.markdown(f"##### Raw Text on Page {page_choice}")
            st.text_area(
                "Page Text",
                value=active_page.text or "(Empty or image-only page)",
                height=400,
                label_visibility="collapsed"
            )

else:
    # Empty State Hero
    st.info("👆 Get started by uploading a PDF, DOCX, or TXT file above, or click 'Load Sample Document' in the sidebar!")
    st.markdown("""
    ### 🌟 Why DocuMind?
    - 🎓 **Students**: Convert dense textbooks and lecture notes into interactive flashcards, practice quizzes, and high-yield study guides.
    - 🔬 **Researchers**: Extract methodology, datasets, benchmarks, and citations from scientific papers with verbatim page citations.
    - 💼 **Professionals**: Turn lengthy corporate contracts, agreements, and annual reports into BLUF executive summaries and downloadable CSV data tables.
    """)
