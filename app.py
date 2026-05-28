import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

# ── Load API key ───────────────────────────────────────
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# ── Page config ───────────────────────────────────────
st.set_page_config(
    page_title="Demand Knowlegde Assistant",
    page_icon="📋",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #f8f9fa; }

    .main-header {
        background: linear-gradient(135deg, #1e3a5f, #2d6a9f);
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 20px;
        color: white;
    }
    .main-header h1 {
        color: white;
        font-size: 24px;
        margin: 0;
        font-weight: 600;
    }
    .main-header p {
        color: #b8d4f0;
        margin: 5px 0 0;
        font-size: 14px;
    }
    .status-pill {
        display: inline-block;
        background: #d4edda;
        color: #155724;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 500;
        margin-top: 8px;
    }
    .doc-card {
        background: white;
        border-left: 3px solid #2d6a9f;
        padding: 8px 12px;
        border-radius: 4px;
        margin-bottom: 8px;
        font-size: 13px;
        color: #333;
    }
    .question-bubble {
        background: #2d6a9f;
        color: white;
        padding: 12px 16px;
        border-radius: 12px 12px 4px 12px;
        margin: 8px 0;
        font-size: 14px;
        max-width: 80%;
        margin-left: auto;
    }
    .answer-bubble {
        background: white;
        border: 1px solid #e0e0e0;
        padding: 14px 16px;
        border-radius: 12px 12px 12px 4px;
        margin: 8px 0;
        font-size: 14px;
        max-width: 85%;
        line-height: 1.6;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
</style>
""", unsafe_allow_html=True)


# ── Load RAG chain (cached) ───────────────────────────
@st.cache_resource
def load_rag_chain():
    embedding_model = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vectorstore = Chroma(
        persist_directory="vectorstore",
        embedding_function=embedding_model
    )
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=groq_api_key,
        temperature=0.2
    )
    prompt = ChatPromptTemplate.from_template("""
You are a helpful Business Analyst colleague answering questions
about solution documents.

Respond like a knowledgeable teammate — clear, direct, and conversational.
Use simple language. Get to the point first, then add detail if needed.
If something is not explicitly stated but can be reasonably inferred
from the context, state your inference clearly and briefly.
If the answer is truly not in the documents, say:
"I couldn't find that in the documents — you may need to check with the team."

Context:
{context}

Question:
{question}

Answer:
""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs,
         "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain


# ── Load vectorstore separately for impact analysis ───
@st.cache_resource
def load_vectorstore():
    embedding_model = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    return Chroma(
        persist_directory="vectorstore",
        embedding_function=embedding_model
    )


# ── Sidebar ───────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📁 Loaded Documents")
    docs_folder = "documents"
    if os.path.exists(docs_folder):
        word_files = [f for f in os.listdir(docs_folder)
                      if f.endswith('.docx')]
        if word_files:
            for file in word_files:
                name = file.replace('.docx', '').replace('_', ' ')
                st.markdown(
                    f'<div class="doc-card">📄 {name}</div>',
                    unsafe_allow_html=True
                )
        else:
            st.caption("No documents loaded")

    st.markdown("---")
    st.markdown("### ⚡ Mode")
    analysis_mode = st.radio(
        "Select mode:",
        ["💬 Q&A Mode", "🔍 Impact Analysis Mode"],
        index=0
    )

    st.markdown("---")
    st.markdown("### ℹ️ How to use")
    if analysis_mode == "💬 Q&A Mode":
        st.caption("Ask questions about requirements, dependencies, business rules, or user flows in plain English.")
    else:
        st.caption("Describe a new requirement. The bot will analyse what existing features are affected and flag any risks or conflicts.")

    st.markdown("---")
    st.markdown("### 📝 Session Summary")

    if st.button("📋 Summarise Session"):
        if not st.session_state.get("messages"):
            st.warning("No conversation to summarise yet.")
        else:
            conversation = ""
            for message in st.session_state.messages:
                role = "User" if message["role"] == "user" else "Assistant"
                conversation += f"{role}: {message['content']}\n\n"

            summary_prompt = f"""
You are a Business Analyst assistant.
Review this conversation and extract ONLY:
1. Key decisions made or confirmed
2. Dependencies identified
3. Important business rules mentioned
4. Any open points or things needing clarification

Format it clearly with headings.
Keep it concise — this will be shared with the team.

Conversation:
{conversation}

Summary:
"""
            with st.spinner("Generating summary..."):
                summary_response = ChatGroq(
                    model="llama-3.3-70b-versatile",
                    api_key=groq_api_key,
                    temperature=0.1
                ).invoke(summary_prompt)
                st.session_state.summary = summary_response.content

    if "summary" in st.session_state and st.session_state.summary:
        st.markdown(st.session_state.summary)
        st.download_button(
            label="⬇️ Download Summary",
            data=st.session_state.summary,
            file_name="ba_session_summary.txt",
            mime="text/plain"
        )

    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.pop("summary", None)
        st.rerun()


# ── Header ────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📋 BA Knowledge Assistant</h1>
    <p>Ask questions about your solution documents — or analyse the impact of new requirements</p>
    <span class="status-pill">✅ Knowledge base active</span>
</div>
""", unsafe_allow_html=True)

# ── Load resources ────────────────────────────────────
with st.spinner("Loading knowledge base..."):
    rag_chain = load_rag_chain()
    vectorstore = load_vectorstore()

# ── Chat history ──────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    if message["role"] == "user":
        st.markdown(
            f'<div class="question-bubble">🧑 {message["content"]}</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="answer-bubble">🤖 {message["content"]}</div>',
            unsafe_allow_html=True
        )

# ── Chat input ────────────────────────────────────────
if analysis_mode == "💬 Q&A Mode":
    placeholder = "Ask about requirements, dependencies, or business rules..."
else:
    placeholder = "Describe a new requirement to analyse its impact..."

if prompt_input := st.chat_input(placeholder):

    # Show user message
    st.markdown(
        f'<div class="question-bubble">🧑 {prompt_input}</div>',
        unsafe_allow_html=True
    )
    st.session_state.messages.append(
        {"role": "user", "content": prompt_input}
    )

    # ── Impact Analysis Mode ──────────────────────────
    if analysis_mode == "🔍 Impact Analysis Mode":

        related_chunks = vectorstore.similarity_search(
            prompt_input, k=6
        )
        context = "\n\n".join(
            [doc.page_content for doc in related_chunks]
        )

        impact_prompt = f"""
You are a Senior Business Analyst performing an impact assessment.

A new requirement has been described below. Using the existing
solution documentation provided as context, analyse the impact.

Structure your response exactly as follows:

## New Requirement
Restate the requirement in one clear sentence.

## Existing Features That May Get Affected
List each existing feature or flow that this requirement
touches or changes. For each one explain why it is affected.

## Dependencies You Should Consider
List any existing dependencies, integrations, or systems
that need to be aware of or updated for this requirement.

## Risks and Conflicts
Identify any conflicts with existing business rules or
logic that this requirement might create.

## Recommended Next Steps
What should the BA and development team do before
implementing this requirement?

Existing Documentation Context:
{context}

New Requirement:
{prompt_input}

Impact Analysis:
"""
        with st.spinner("Analysing impact against existing documents..."):
            impact_response = ChatGroq(
                model="llama-3.3-70b-versatile",
                api_key=groq_api_key,
                temperature=0.2
            ).invoke(impact_prompt)
            answer = impact_response.content

    # ── Q&A Mode ──────────────────────────────────────
    else:
        with st.spinner("Searching documents..."):
            answer = rag_chain.invoke(prompt_input)

    # Show answer
    st.markdown(
        f'<div class="answer-bubble">🤖 {answer}</div>',
        unsafe_allow_html=True
    )
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )