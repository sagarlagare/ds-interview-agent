import streamlit as st
from main import graph  # import your LangGraph

st.title("🎯 Data Science Interview Agent")

query = st.text_input("Ask your ML question:")

if st.button("Generate Answer"):
    if query:
        with st.spinner("Thinking..."):
            result = graph.invoke({"query": query})
            st.write(result["final"])