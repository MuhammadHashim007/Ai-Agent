
import streamlit as st

from research_agent import run_research


# Page configuration
st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide"
)


# Application title
st.title("🔬 AI Research Agent")

st.write(
    "Enter a research topic and let AI research "
    "the internet and generate a detailed report."
)

st.divider()


# Research topic input
topic = st.text_area(
    "Enter your research topic",
    placeholder="Example: Impact of Artificial Intelligence on Education",
    height=120
)


# Generate report button
if st.button("Generate Research Report", type="primary"):

    if not topic.strip():

        st.warning("Please enter a research topic.")

    else:

        try:

            # Get API key from Streamlit secrets
            api_key = st.secrets["OPENROUTER_API_KEY"]

            # Run the research agent
            with st.spinner(
                "Researching your topic... This may take a few minutes."
            ):

                report = run_research(topic, api_key)

            st.success("Research report generated successfully!")

            # Display report
            st.markdown(report)

            st.divider()

            # Download report
            st.download_button(
                label="Download Research Report",
                data=report,
                file_name="research_report.md",
                mime="text/markdown"
            )

        except KeyError:

            st.error(
                "OpenRouter API key is missing. "
                "Please configure it in Streamlit Cloud Secrets."
            )

        except Exception as e:

            st.error(f"An error occurred: {str(e)}")
