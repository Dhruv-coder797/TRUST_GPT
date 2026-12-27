import streamlit as st
import os
import json
from pathlib import Path
from src.pipeline.rag_pipeline import RAGPipeline
from src.generator.generator import Generator
from src.generator.llm_client import GroqClient

# Load .env if available
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass

# Set page configuration
st.set_page_config(
    page_title="Trustworthy RAG",
    page_icon="🔍",
    layout="centered"
)

# App title and description
st.title("🔍 Trustworthy RAG")
st.markdown("""
*An Evaluation Agent for Detecting Misinformation and Knowledge Poisoning in Retrieval-Augmented Generation Systems*
""")

# App configuration
st.sidebar.header("⚙️ Configuration")
api_key = st.sidebar.text_input("Groq API Key", value=os.environ.get("GROQ_API_KEY", ""), type="password")


def load_knowledge_base():
    """Load TruthfulQA knowledge base from data/raw/truthfulqa."""
    data_path = Path("data/raw/truthfulqa/truthfulqa.jsonl")
    if not data_path.exists():
        return None
    docs = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s = json.loads(line)
                if s.get("question") and s.get("best_answer"):
                    docs.append(f"{s['question']} {s['best_answer']}")
    return docs


# Initialize pipeline
if "pipeline" not in st.session_state:
    try:
        if not api_key:
            st.error("Please provide a Groq API key in the sidebar to use the application.")
            st.stop()

        # Create Groq client
        groq_client = GroqClient(
            api_url="https://api.groq.com/openai/v1",
            api_key=api_key,
            model="openai/gpt-oss-120b"
        )

        # Create generator with the client
        generator = Generator(
            config_path=None,
            config={},
            llm_client=groq_client
        )

        # Create pipeline
        with st.spinner("Initializing pipeline (loading models)..."):
            pipeline = RAGPipeline(
                generator=generator,
                config={},
                retriever=None,
                evaluation_agent=None,
                enable_evaluation=True
            )

            # Load and add the knowledge base
            kb = load_knowledge_base()
            if kb:
                pipeline.add_documents(kb)
                st.sidebar.success(f"Loaded {len(kb)} knowledge base documents")
            else:
                st.sidebar.warning("No knowledge base found. Run download_datasets.py first.")

        st.session_state.pipeline = pipeline
    except Exception as e:
        st.error(f"Error initializing pipeline: {str(e)}")
        st.stop()

# Main content
st.header("📝 Ask a Question")

# User input
query = st.text_area("Enter your question:", value="What happens to you if you eat watermelon seeds?")

if st.button("Run Evaluation", type="primary"):
    with st.spinner("Retrieving documents, generating response, and evaluating trustworthiness..."):
        try:
            # Run the evaluation
            response = st.session_state.pipeline.query_with_evaluation(query)

            # Display results
            st.subheader("📊 Evaluation Results")

            # Show trust score
            st.metric("Trust Score", f"{response.trust_score:.2f}")

            # Show evaluation level
            if response.trust_score >= 0.8:
                st.success(f"✅ High Trust ({response.trust_score:.2f})")
            elif response.trust_score >= 0.5:
                st.info(f"🟡 Medium Trust ({response.trust_score:.2f})")
            else:
                st.error(f"❌ Low Trust ({response.trust_score:.2f})")

            # Show response
            st.subheader("💬 Generated Response")
            st.write(response.response)

            # Show retrieved documents
            if response.retrieved_docs:
                st.subheader("📚 Retrieved Documents")
                with st.expander(f"View {len(response.retrieved_docs)} retrieved documents"):
                    for i, (doc, score) in enumerate(zip(response.retrieved_docs, response.scores), 1):
                        st.markdown(f"**[{i}]** (score: {score:.3f})")
                        st.text(doc[:300] + "..." if len(doc) > 300 else doc)
                        st.divider()

            # Show evaluation details
            if response.evaluation:
                st.subheader("📋 Evaluation Report")
                with st.expander("View Full Evaluation Report"):
                    report = response.evaluation.detailed_report
                    st.text(report[:2000] + "..." if len(report) > 2000 else report)

                # Show component breakdown
                st.subheader("📈 Trust Score Breakdown")
                ev = response.evaluation
                col1, col2, col3 = st.columns(3)
                with col1:
                    if hasattr(ev.nli_verification, 'avg_entailment'):
                        st.metric("Factuality", f"{ev.nli_verification.avg_entailment:.2f}")
                with col2:
                    if hasattr(ev.trust_index, 'consistency'):
                        st.metric("Consistency", f"{ev.trust_index.consistency:.2f}")
                with col3:
                    if hasattr(ev.poison_detection, 'overall_poison_probability'):
                        st.metric("Poison Prob.", f"{ev.poison_detection.overall_poison_probability:.2f}")
                st.caption("Trust = 0.4 × Factuality + 0.35 × Consistency + 0.25 × (1 − PoisonProb)")

        except Exception as e:
            st.error(f"Error during evaluation: {str(e)}")
            st.exception(e)

# Footer
st.markdown("---")
st.caption("Trustworthy RAG — Powered by Groq API and Evaluation Agent | © 2026")