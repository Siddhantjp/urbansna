import streamlit as st
from pathlib import Path
import subprocess

st.title("Urban Service Equity Analyzer")

csv = st.file_uploader("Upload your CSV file", type="csv")

if csv:
    path = Path("input.csv")
    path.write_bytes(csv.read())

    st.info("Processing your file... This may take a few seconds.")
    with st.spinner("Running analysis..."):

        # Capture stdout & stderr from the processing script
        process = subprocess.run(
            ["python", "app.py", str(path)],
            capture_output=True, text=True, shell=True
        )

    # Display console output
    st.subheader("Console Output (Analysis Summary)")
    if process.stdout:
        st.code(process.stdout, language="text")
    else:
        st.warning("No console output received.")

    if process.stderr:
        st.error("Errors:\n" + process.stderr)

    # Display generated HTML
    html_path = Path("amenity_equity_map.html")
    if html_path.exists():
        st.subheader("Generated Amenity Equity Map")
        st.components.v1.html(html_path.read_text(), height=700, scrolling=True)
    else:
        st.error("No HTML map found. Please verify that your processing script saves it correctly.")
