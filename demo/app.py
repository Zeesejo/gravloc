"""Streamlit interface for the Gravloc spacecraft-hardware prototype."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import LLM_BACKEND, PARTS_CSV, pipeline_is_current, write_pipeline_manifest

st.set_page_config(page_title="Gravloc Space Hardware", layout="wide")


@st.cache_resource
def load_pipeline():
    """Build missing or stale generated artifacts, then cache runtime objects."""
    if not pipeline_is_current():
        st.sidebar.warning("Building the local search index...")
        from src.extraction.extractor import run_extraction
        from src.search.embedder import build_embeddings
        from src.search.index import build_index
        from src.search.searcher import reset_cache

        frame = run_extraction()
        if frame.empty:
            raise RuntimeError("No component records are available.")
        embeddings = build_embeddings(frame)
        index = build_index(embeddings)
        if index.ntotal != len(embeddings):
            raise RuntimeError("Index and chunk embedding row counts differ.")
        write_pipeline_manifest(len(frame), len(embeddings))
        reset_cache()

    from src.chatbot.rag import GravlocChatbot
    from src.search.searcher import build_comparison, search

    return search, build_comparison, GravlocChatbot()


st.sidebar.title("Gravloc")
st.sidebar.markdown(
    "Spacecraft-hardware discovery, engineering comparison, and procurement-enquiry prototype."
)
st.sidebar.warning(
    "Retrieval is not compliance. Extracted technical and commercial values require "
    "verification against the cited datasheet page and supplier."
)

try:
    search_fn, comparison_fn, chatbot = load_pipeline()
    ready_catalog = pd.read_csv(PARTS_CSV)
    real_count = int(ready_catalog["source_kind"].eq("uploaded_datasheet").sum())
    st.sidebar.success(
        f"Local pipeline ready: {len(ready_catalog)} records ({real_count} datasheets)"
    )
    st.sidebar.caption(f"Assistant backend: {LLM_BACKEND}")
except Exception as exc:
    st.sidebar.error(f"Pipeline error: {exc}")
    st.stop()

search_tab, assistant_tab, rfq_tab = st.tabs(
    ["Search & compare", "Grounded assistant", "RFQ draft"]
)

with search_tab:
    st.header("Spacecraft component search")
    st.caption(
        "Search by engineering intent, then use filters as preliminary screening only. "
        "Final selection requires interface and qualification review."
    )
    query = st.text_input(
        "Engineering query",
        placeholder="e.g. radiation-tolerant flight computer below 2 kg and 25 W",
        key="search_query",
    )

    filter_col1, filter_col2, filter_col3 = st.columns(3)
    with filter_col1:
        catalog_for_filters = pd.read_csv(PARTS_CSV)
        product_types = ["All"] + sorted(
            catalog_for_filters["product_type"].dropna().astype(str).unique().tolist()
        )
        product_type = st.selectbox("Component type", product_types)
    with filter_col2:
        max_mass = st.number_input("Maximum mass (kg)", min_value=0.0, value=0.0, step=0.5)
    with filter_col3:
        frequency = st.number_input(
            "Required frequency (GHz)", min_value=0.0, value=0.0, step=0.1
        )

    filter_col4, filter_col5, filter_col6 = st.columns(3)
    with filter_col4:
        max_power = st.number_input("Maximum power (W)", min_value=0.0, value=0.0, step=5.0)
    with filter_col5:
        min_radiation = st.number_input(
            "Minimum radiation (krad)", min_value=0.0, value=0.0, step=5.0
        )
    with filter_col6:
        min_gain = st.number_input("Minimum gain (dBi)", min_value=0.0, value=0.0, step=0.5)

    top_k = st.slider("Results", min_value=1, max_value=8, value=5)
    if query.strip():
        filters = {
            "product_type": product_type,
            "max_mass_kg": max_mass or None,
            "max_power_w": max_power or None,
            "min_radiation_krad": min_radiation or None,
            "frequency_ghz": frequency or None,
            "min_gain_dbi": min_gain or None,
        }
        with st.spinner("Searching local catalog..."):
            results = search_fn(query, top_k=top_k, filters=filters)
        st.session_state["latest_results"] = results

        if not results:
            st.warning("No record passed the current semantic query and filters.")
        else:
            for position, result in enumerate(results, 1):
                identifier = result.get("part_number") or result.get("catalog_id")
                title = (
                    f"{position}. {result.get('product_name') or 'Unnamed component'} "
                    f"[{identifier or 'unidentified'}] - similarity "
                    f"{result['score']:.3f}"
                )
                with st.expander(title, expanded=position == 1):
                    st.error(result["match_status"])
                    metric1, metric2, metric3 = st.columns(3)
                    metric1.metric(
                        "Frequency",
                        f"{result.get('frequency_min_ghz') or 'N/A'} - "
                        f"{result.get('frequency_max_ghz') or 'N/A'} GHz",
                    )
                    metric2.metric("Gain", f"{result.get('gain_dbi') or 'N/A'} dBi")
                    metric3.metric("Polarization", result.get("polarization") or "N/A")
                    st.write(f"**Type:** {result.get('product_type') or 'Not provided'}")
                    st.write(f"**Manufacturer:** {result.get('manufacturer') or 'Not provided'}")
                    st.write(
                        f"**Qualification:** {result.get('qualification_status') or 'Not provided'}"
                    )
                    st.write(
                        f"**Source:** `{result.get('datasheet_source') or 'Not provided'}` "
                        f"page {result.get('matched_page') or 'not identified'} "
                        f"({result.get('source_kind') or 'unknown source kind'})"
                    )
                    st.caption(result.get("matched_excerpt") or "No matched excerpt available.")
                    if st.button(
                        f"Use {identifier or 'component'} in RFQ",
                        key=f"choose_rfq_{position}",
                    ):
                        st.session_state["rfq_part_number"] = identifier
                        st.info("Selected. Open the RFQ draft tab to continue.")

            st.subheader("Comparison")
            st.caption(
                "Values are displayed side by side; the table does not declare a compliant winner."
            )
            st.dataframe(comparison_fn(results).set_index("catalog_id").transpose())

with assistant_tab:
    st.header("Grounded catalog assistant")
    st.caption(
        "Works without an API key. Model-backed answers, when enabled, remain limited to retrieved "
        "catalog context."
    )
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    for message in st.session_state["chat_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if user_input := st.chat_input("Ask about the catalog records..."):
        st.session_state["chat_history"].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence..."):
                answer = chatbot.chat(user_input)
            st.markdown(answer)
        st.session_state["chat_history"].append({"role": "assistant", "content": answer})

    if st.button("Clear assistant history"):
        st.session_state["chat_history"] = []
        chatbot.reset()
        st.rerun()

with rfq_tab:
    st.header("Supplier-neutral RFQ draft")
    st.caption(
        "This creates an enquiry for quotation and evidence. It is not a purchase order and does "
        "not confirm component suitability."
    )
    catalog = pd.read_csv(PARTS_CSV)
    catalog["display_id"] = catalog["part_number"].fillna(catalog["catalog_id"]).astype(str)
    part_numbers = catalog["display_id"].tolist()
    selected_default = st.session_state.get("rfq_part_number")
    default_index = part_numbers.index(selected_default) if selected_default in part_numbers else 0
    selected_part_number = st.selectbox("Reference component", part_numbers, index=default_index)
    selected_part = catalog[catalog["display_id"] == selected_part_number].iloc[0].to_dict()

    summary = {
        key: ("Not provided" if pd.isna(value) else str(value))
        for key, value in selected_part.items()
        if key != "description"
    }
    st.json(summary, expanded=False)
    st.error(
        "Catalog values are unverified unless authoritative evidence says otherwise. The RFQ asks "
        "the recipient to confirm them."
    )

    requester_col, mission_col = st.columns(2)
    with requester_col:
        name = st.text_input("Full name")
        company = st.text_input("Organisation")
        email = st.text_input("Email")
        phone = st.text_input("Phone")
    with mission_col:
        mission_application = st.text_input("Mission / application")
        quantity = st.number_input("Quantity", min_value=1, value=1)
        notes = st.text_area("Requirements and questions")

    if st.button("Generate RFQ package", type="primary"):
        if not name.strip() or not email.strip():
            st.warning("Please provide at least your name and email.")
        else:
            from src.rfq.generator import generate_rfq_email, generate_rfq_pdf

            requester = {
                "name": name,
                "company": company,
                "email": email,
                "phone": phone,
                "mission_application": mission_application,
                "quantity": quantity,
                "notes": notes,
            }
            pdf_path = generate_rfq_pdf(selected_part, requester)
            email_draft = generate_rfq_email(selected_part, requester)
            st.success("RFQ enquiry generated with verification requests.")
            st.download_button(
                "Download RFQ PDF",
                data=pdf_path.read_bytes(),
                file_name=pdf_path.name,
                mime="application/pdf",
            )
            with st.expander("Preview email draft", expanded=True):
                st.code(email_draft, language="text")
