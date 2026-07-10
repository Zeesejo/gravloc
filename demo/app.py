"""
Gravloc AI Demo - Streamlit App
================================
Run with: streamlit run demo/app.py

Tabs:
  1. Product Search  - Semantic search
  2. AI Assistant    - RAG chatbot
  3. RFQ Generator   - Generate prefilled RFQ PDF / email
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
from config import PARTS_CSV, SAFETY_CRITICAL_TYPES

st.set_page_config(
    page_title="Gravloc AI",
    page_icon="⚙️",
    layout="wide",
)

# ── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Gravloc AI")
st.sidebar.markdown(
    "AI-powered product discovery, chatbot, and RFQ generation "
    "for Gravloc mechanical safety valves and couplers."
)
st.sidebar.markdown("---")
st.sidebar.caption("Pipeline status")

@st.cache_resource
def load_pipeline():
    """Load all pipeline components once."""
    # Ensure index exists; if not, run pipeline automatically
    from config import FAISS_INDEX, PARTS_CSV
    if not FAISS_INDEX.exists() or not PARTS_CSV.exists():
        st.sidebar.warning("Running pipeline setup (first run)...")
        from src.extraction.extractor import run_extraction
        from src.search.embedder import build_embeddings
        from src.search.index import build_index
        df = run_extraction()
        build_embeddings(df)
        build_index()
    from src.search.searcher import search
    from src.chatbot.rag import GravlocChatbot
    chatbot = GravlocChatbot()
    return search, chatbot

try:
    search_fn, chatbot = load_pipeline()
    st.sidebar.success("Pipeline ready ✓")
except Exception as e:
    st.sidebar.error(f"Pipeline error: {e}")
    st.stop()

# ── Main tabs ──────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Product Search", "🤖 AI Assistant", "📋 RFQ Generator"])

# ─── Tab 1: Semantic Search ────────────────────────────────────────────────
with tab1:
    st.header("Semantic Product Search")
    st.caption(
        "Search in engineering terms — e.g. *'coupler for 45mm flange, 10kN shear, cold climate'*"
    )

    query = st.text_input(
        "Search query",
        placeholder="e.g. tilt valve for excavator cold climate -30C",
        key="search_query",
    )
    top_k = st.slider("Results to show", 1, 10, 5)

    if query:
        with st.spinner("Searching..."):
            results = search_fn(query, top_k=top_k)

        if not results:
            st.warning("No results found.")
        else:
            for i, r in enumerate(results):
                score_pct = int(r["score"] * 100)
                with st.expander(
                    f"#{i+1}  **{r.get('product_name', 'N/A')}**  "
                    f"[{r.get('part_number', 'N/A')}]  —  Match: {score_pct}%",
                    expanded=(i == 0),
                ):
                    if r.get("safety_warning"):
                        st.error(
                            "⚠️ SAFETY-CRITICAL PRODUCT — "
                            "Verify with Gravloc Engineering before ordering."
                        )
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Rated Load", f"{r.get('rated_load_kn', 'N/A')} kN")
                    col2.metric("Flange Size", f"{r.get('flange_size_mm', 'N/A')} mm")
                    col3.metric("Pressure", f"{r.get('operating_pressure_bar', 'N/A')} bar")

                    col4, col5 = st.columns(2)
                    col4.write(f"**Temperature:** {r.get('temperature_range_c', 'N/A')} °C")
                    col5.write(f"**Material:** {r.get('material', 'N/A')}")

                    st.write(f"**Certifications:** {r.get('certifications', 'N/A')}")
                    st.write(f"**Source:** `{r.get('datasheet_source', 'N/A')}`")

                    if st.button(f"Generate RFQ for {r.get('part_number')}", key=f"rfq_{i}"):
                        st.session_state["rfq_part"] = r
                        st.session_state["active_tab"] = "rfq"
                        st.info("Part selected → switch to **RFQ Generator** tab")

# ─── Tab 2: RAG Chatbot ────────────────────────────────────────────────────
with tab2:
    st.header("AI Product Assistant")
    st.caption(
        "Ask product questions. All answers are grounded in Gravloc datasheets "
        "— no hallucinated specs."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("Ask about Gravloc products..."):
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = chatbot.chat(user_input)
            st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

    if st.button("Clear chat"):
        st.session_state.chat_history = []
        chatbot.reset()
        st.rerun()

# ─── Tab 3: RFQ Generator ──────────────────────────────────────────────────
with tab3:
    st.header("RFQ Generator")
    st.caption("Select a part and fill in your details to generate a prefilled RFQ PDF or email.")

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Product")
        if PARTS_CSV.exists():
            df = pd.read_csv(PARTS_CSV)
            part_options = df["part_number"].dropna().tolist()
            selected_pn = st.selectbox(
                "Select part",
                options=part_options,
                index=0 if "rfq_part" not in st.session_state else (
                    part_options.index(st.session_state["rfq_part"].get("part_number"))
                    if st.session_state["rfq_part"].get("part_number") in part_options else 0
                ),
            )
            part_row = df[df["part_number"] == selected_pn].iloc[0].to_dict()
        else:
            st.warning("No parts catalog found. Run pipeline first.")
            part_row = {}

        if part_row:
            st.json(
                {
                    k: v for k, v in part_row.items()
                    if k not in ("description", "datasheet_source") and v
                },
                expanded=False,
            )
            if str(part_row.get("product_type", "")).lower() in SAFETY_CRITICAL_TYPES:
                st.error("⚠️ Safety-critical product — engineer verification required.")

    with col_right:
        st.subheader("Your Details")
        name = st.text_input("Full Name")
        company = st.text_input("Company")
        email = st.text_input("Email")
        phone = st.text_input("Phone")
        machine_type = st.text_input("Machine / Application")
        quantity = st.number_input("Quantity", min_value=1, value=1)
        notes = st.text_area("Additional Notes")

    if st.button("Generate RFQ", type="primary"):
        if not name or not email:
            st.warning("Please provide at least your name and email.")
        else:
            from src.rfq.generator import generate_rfq_pdf, generate_rfq_email
            customer = {
                "name": name, "company": company, "email": email,
                "phone": phone, "machine_type": machine_type,
                "quantity": quantity, "notes": notes,
            }
            pdf_path = generate_rfq_pdf(part_row, customer)
            email_body = generate_rfq_email(part_row, customer)

            st.success(f"RFQ generated!")

            with open(pdf_path, "rb") as f:
                st.download_button(
                    "⬇️ Download RFQ PDF",
                    data=f,
                    file_name=pdf_path.name,
                    mime="application/pdf",
                )

            with st.expander("Preview email draft"):
                st.code(email_body, language="markdown")
