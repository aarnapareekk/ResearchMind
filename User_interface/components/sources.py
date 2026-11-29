import streamlit as st


def render_sources(sources: list):
    if not sources:
        st.markdown("<div style='color:#374151; font-size:13px;'>No sources found.</div>", unsafe_allow_html=True)
        return

    chips = "".join(
        f"<span class='source-chip'>📄 {source}</span>"
        for source in sources
    )
    st.markdown(f"<div style='margin-top:4px;'>{chips}</div>", unsafe_allow_html=True)
