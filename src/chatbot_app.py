import streamlit as st
from rag_pipeline import get_rag_chain
import os
import re

# -----------------------------------------------------
# 🌿 Streamlit Page Configuration
# -----------------------------------------------------
st.set_page_config(
    page_title="🌾 Natural Farming RAG Chatbot",
    page_icon="🌱",
    layout="centered",
)

# -----------------------------------------------------
# 🌿 Custom CSS Styling
# -----------------------------------------------------
st.markdown(
    """
    <style>
        /* Suggested Query Buttons */
        /* 🔹 Suggested Queries Styling */
        .suggestion-container {
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 10px;
            margin-bottom: 1.5em;
        }

        div.stButton > button {
            background-color: #14532d;
            color: #e6f4ea;
            border-radius: 8px;
            border: 1px solid #1e7c4a;
            padding: 0.5em 1.2em;
            font-size: 14px;
            cursor: pointer;
            transition: all 0.25s ease-in-out;
            white-space: nowrap;
        }

        div.stButton > button:hover {
            background-color: #1e7c4a;
            transform: scale(1.05);
        }

        /* General App Theme */
        body {
            background-color: #0d1117;
            color: #e6f4ea;
        }

        /* Header Styling */
        .title {
            font-size: 42px;
            font-weight: 700;
            color: #ffffff;
            text-align: center;
            margin-bottom: 0.2em;
        }

        /* Subtitle — force single line */
        .subtitle {
            font-size: 18px;
            text-align: center;
            color: #b0b0b0;
            margin-bottom: 2em;
            white-space: nowrap;
            overflow: visible;
            text-overflow: unset;
            width: 100%;
        }

        /* Text Input Label */
        .stTextInput label {
            font-size: 16px;
            font-weight: 500;
            color: #e0e0e0;
        }

        /* Animated Answer Box */
        @keyframes fadeIn {
            from {opacity: 0; transform: translateY(10px);}
            to {opacity: 1; transform: translateY(0);}
        }

        .animated-box {
            background-color: #0d4023;
            padding: 1.5em;
            border-radius: 12px;
            color: #d4f8d4;
            font-size: 16px;
            line-height: 1.6;
            animation: fadeIn 0.8s ease-in-out;
            margin-top: 1em;
            box-shadow: 0px 0px 10px rgba(0,255,100,0.1);
        }

        /* Sources Section */
        .source-title {
            font-size: 22px;
            font-weight: 700;
            color: #e6f4ea;
            margin-top: 2em;
        }

        .source-box {
            background-color: #08331d;
            color: #a8f0a5;
            padding: 0.6em 1em;
            border-radius: 10px;
            margin-bottom: 6px;
            font-size: 15px;
        }

        /* Scrollbar Styling */
        ::-webkit-scrollbar {
            width: 8px;
        }
        ::-webkit-scrollbar-thumb {
            background-color: #14532d;
            border-radius: 4px;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------
# 🌾 Title and Subtitle
# -----------------------------------------------------
st.markdown("<div class='title'>🌾 Natural Farming RAG Chatbot</div>", unsafe_allow_html=True)
st.markdown(
    """
    <div class='subtitle'>
        Ask me anything about <b>Natural Farming</b> — soil health, composting, pest control, crop rotation, etc.
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------
# 🌿 Load RAG Chain
# -----------------------------------------------------
if "chain" not in st.session_state:
    with st.spinner("🔄 Loading knowledge base..."):
        st.session_state.chain = get_rag_chain()

# -----------------------------------------------------
# 💬 Chat Interface
# -----------------------------------------------------
user_query = st.text_input("💭 Ask your question here:", placeholder="e.g., What is Natural Farming?")

# -----------------------------------------------------
# 💡 Suggested Queries Section
# -----------------------------------------------------
suggestions = [
    "What is natural farming?",
    "What are the natural farming principles?",
    "What is Jeevamrit and Beejamrit in natural farming?",
    "What is Zero-Budget Natural Farming (ZBNF)?",
]

st.markdown("<h4 style='color:#e6f4ea; margin-top:1em;'>💡 Suggested Queries:</h4>", unsafe_allow_html=True)

# Use container to keep layout clean
with st.container():
    st.markdown("<div class='suggestion-container'>", unsafe_allow_html=True)
    for i, question in enumerate(suggestions):
        if st.button(question, key=f"suggest_{i}"):
            st.session_state["user_query"] = question
            user_query = question
    st.markdown("</div>", unsafe_allow_html=True)
# -----------------------------------------------------
# 🧠 Query Processing
# -----------------------------------------------------
if user_query:
    with st.spinner("🤔 Thinking..."):
        try:
            response = st.session_state.chain.invoke({"query": user_query})
            answer_text = response["result"]

            # ✅ Convert markdown syntax (**bold**, *italic*) into HTML manually
            answer_html = re.sub(r"\*\*(.*?)\*\*", r"<b>\\1</b>", answer_text)
            answer_html = re.sub(r"\*(.*?)\*", r"<i>\\1</i>", answer_html)

            # ✅ Render inside styled green box
            st.markdown(
                f"""
                <div class="animated-box">
                    {answer_html}
                </div>
                """,
                unsafe_allow_html=True
            )

            # 📚 Display Sources
            if response.get("source_documents"):
                st.markdown("<div class='source-title'>📚 Sources:</div>", unsafe_allow_html=True)
                for doc in response["source_documents"]:
                    src = doc.metadata.get("source", "Unknown document")
                    st.markdown(
                        f"<div class='source-box'>• {os.path.basename(src)}</div>",
                        unsafe_allow_html=True
                    )

        except Exception as e:
            st.error(f"⚠️ Error: {e}")
