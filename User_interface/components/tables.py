import streamlit as st
import pandas as pd


def render_tables(tables: list):
    if not tables:
        return

    for table in tables:
        with st.expander(
            f"📋  Table {table['table_id']}  ·  {table['paper']}  ·  Page {table['page']}",
            expanded=True,
        ):
            try:
                lines = [l.strip() for l in table["text"].splitlines() if l.strip()]
                rows  = [[c.strip() for c in line.split("|")] for line in lines]

                if len(rows) < 2:
                    st.code(table["text"], language=None)
                    continue

                max_cols = max(len(r) for r in rows)
                header   = (rows[0] + [""] * max_cols)[:max_cols]
                data     = [(r + [""] * max_cols)[:max_cols] for r in rows[1:]]

                seen    = {}
                cleaned = []
                for i, col in enumerate(header):
                    col = col.strip() or f"Column {i+1}"
                    if col in seen:
                        seen[col] += 1
                        col = f"{col}_{seen[col]}"
                    else:
                        seen[col] = 0
                    cleaned.append(col)

                df = pd.DataFrame(data, columns=cleaned)
                st.dataframe(df, use_container_width=True, hide_index=True)

            except Exception:
                st.code(table["text"], language=None)
