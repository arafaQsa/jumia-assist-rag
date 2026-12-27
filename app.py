import os
from pathlib import Path

import numpy as np
import streamlit as st

from rag.embeddings import SentenceTransformerEmbedder
from rag.generation import GeminiGenerator, MissingApiKeyError
from rag.guards import GUARD_MESSAGES, classify_scope
from rag.ingestion import load_chunks
from rag.prompts import ABSTENTION_MESSAGES, detect_language
from rag.retrieval import DenseRetriever, has_sufficient_evidence

BASE_DIR = Path(__file__).resolve().parent
DENSE_THRESHOLD = float(os.environ.get("DENSE_THRESHOLD", "0.80"))
TOP_K = 4

st.set_page_config(page_title="JumiaAssist", page_icon="🛒", layout="centered")


@st.cache_resource(show_spinner="Loading embedding model...")
def load_retriever():
    chunks = load_chunks(BASE_DIR / "data" / "processed" / "chunks.json")
    embedder = SentenceTransformerEmbedder()
    embeddings_path = BASE_DIR / "data" / "processed" / "embeddings.npy"
    embeddings_json = BASE_DIR / "data" / "processed" / "embeddings.json"
    if embeddings_path.exists():
        embeddings = np.load(embeddings_path)
    elif embeddings_json.exists():
        import json

        embeddings = np.asarray(
            json.loads(embeddings_json.read_text(encoding="utf-8")), dtype=np.float32
        )
    else:
        embeddings = embedder.encode_passages([chunk["text"] for chunk in chunks])
    return DenseRetriever(chunks, embeddings, embedder)


def get_secret(name):
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    return value or os.environ.get(name)


def answer_question(question, retriever):
    language = detect_language(question)
    if classify_scope(question) == "live_data":
        return GUARD_MESSAGES[language], [], "guarded"
    evidence = retriever.search(question, top_k=TOP_K)
    if not has_sufficient_evidence(evidence, DENSE_THRESHOLD):
        return ABSTENTION_MESSAGES[language], evidence, "abstained"
    api_key = get_secret("GEMINI_API_KEY")
    model_name = get_secret("GEMINI_MODEL") or "gemini-3.5-flash-lite"
    if not api_key:
        notice = (
            "وضع الاستخراج المؤقت: لم يتم إعداد مفتاح Gemini بعد، لذلك أعرض الأدلة المسترجعة فقط دون توليد إجابة."
            if language == "ar"
            else "Extractive fallback: no Gemini API key is configured yet, so only the retrieved evidence is shown without a generated answer."
        )
        return notice, evidence, "extractive"
    try:
        generator = GeminiGenerator(api_key=api_key, model_name=model_name)
        return generator.generate(question, evidence), evidence, "generated"
    except MissingApiKeyError:
        return ABSTENTION_MESSAGES[language], evidence, "abstained"
    except Exception:
        message = (
            "حدث خطأ أثناء الاتصال بخدمة التوليد. يمكنك مراجعة الأدلة المسترجعة بالأسفل أو المحاولة مرة أخرى."
            if language == "ar"
            else "The generation service could not be reached. You can review the retrieved evidence below or try again."
        )
        return message, evidence, "error"


st.title("JumiaAssist")
st.caption(
    "Independent academic prototype based on public Jumia Egypt Help Center content. "
    "Not affiliated with Jumia. It cannot access orders, accounts, payments, or delivery status."
)
st.caption(
    "نموذج أكاديمي مستقل يعتمد على محتوى مركز مساعدة جوميا مصر العام. "
    "غير تابع لجوميا، ولا يمكنه الوصول إلى الطلبات أو الحسابات أو المدفوعات أو حالة التوصيل."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

try:
    load_retriever()
except Exception:
    pass

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(
            f'<div dir="auto">{message["content"]}</div>', unsafe_allow_html=True
        )
        if message.get("evidence"):
            with st.expander("Sources used / المصادر المستخدمة"):
                for item in message["evidence"]:
                    st.markdown(
                        f"**[{item['source_title']}]({item['source_url']})** — "
                        f"{item['section']} · score {item['score']:.3f}"
                    )
                    st.markdown(
                        f'<div dir="auto">{item["text"]}</div>',
                        unsafe_allow_html=True,
                    )

question = st.chat_input("Ask in Arabic or English / اسأل بالعربية أو الإنجليزية")
if question:
    cleaned = question.strip()
    if not cleaned:
        st.warning("Please enter a question. / من فضلك أدخل سؤالًا.")
    else:
        st.session_state.messages.append({"role": "user", "content": cleaned})
        with st.chat_message("user"):
            st.markdown(f'<div dir="auto">{cleaned}</div>', unsafe_allow_html=True)
        with st.chat_message("assistant"):
            with st.spinner("Searching official help content..."):
                try:
                    retriever = load_retriever()
                except Exception:
                    st.error(
                        "The embedding model could not be loaded. "
                        "Please check the deployment resources and try again."
                    )
                    st.stop()
                answer, evidence, _mode = answer_question(cleaned, retriever)
            st.markdown(f'<div dir="auto">{answer}</div>', unsafe_allow_html=True)
            with st.expander("Sources used / المصادر المستخدمة"):
                for item in evidence:
                    st.markdown(
                        f"**[{item['source_title']}]({item['source_url']})** — "
                        f"{item['section']} · score {item['score']:.3f}"
                    )
                    st.markdown(
                        f'<div dir="auto">{item["text"]}</div>',
                        unsafe_allow_html=True,
                    )
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "evidence": evidence}
        )
