import streamlit as st

API_BASE = "http://localhost:8000"


def render_figures(figures: list):
    if not figures:
        return

    cols = st.columns(min(len(figures), 3), gap="medium")

    for i, fig in enumerate(figures):
        with cols[i % 3]:
            image_url = f"{API_BASE}{fig['image_url']}"
            score     = fig.get("score", 0.0)
            score_color = "#4ade80" if score >= 0.6 else "#fbbf24" if score >= 0.4 else "#f87171"

            st.markdown(f"""
            <div class='figure-card'>
                <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;'>
                    <span style='color:#60a5fa; font-weight:700; font-size:13px; text-transform:uppercase; letter-spacing:0.5px;'>
                        Figure {fig['figure_id']}
                    </span>
                    <span style='background:#0a1628; color:{score_color}; border:1px solid {score_color}33;
                                 padding:2px 10px; border-radius:999px; font-size:11px; font-weight:700; font-family:monospace;'>
                        {score:.3f}
                    </span>
                </div>
                <div class='meta-text'>
                    📄 {fig['paper']} &nbsp;·&nbsp; Page {fig['page']}
                </div>
            </div>
            """, unsafe_allow_html=True)

            try:
                st.image(
                    image_url,
                    use_container_width=True,
                    caption=fig.get("description", "")[:120] + ("..." if len(fig.get("description", "")) > 120 else ""),
                )
            except Exception:
                st.warning(f"Could not load image")

            st.markdown(
                f"<a href='{image_url}' target='_blank' "
                f"style='color:#3b82f6; font-size:12px; font-weight:500; text-decoration:none;'>"
                f"↗ Open full resolution</a>",
                unsafe_allow_html=True,
            )
