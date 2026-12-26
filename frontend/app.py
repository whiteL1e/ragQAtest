"""Streamlit chat UI with document management sidebar."""

from __future__ import annotations

import streamlit as st
from api_client import BackendClient, BackendError

st.set_page_config(page_title="RAG 知识库问答", page_icon="📚", layout="wide")


@st.cache_resource
def get_client() -> BackendClient:
    return BackendClient()


client = get_client()

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []


def show_error(exc: Exception) -> None:
    if isinstance(exc, BackendError):
        st.error(f"{exc.code}: {exc}")
    else:
        st.error(f"无法连接后端：{exc}")


with st.sidebar:
    st.title("📚 知识库")
    try:
        health = client.health()
        if health.get("status") == "ok":
            st.success("服务正常")
        else:
            failed = ", ".join(k for k, v in health.get("checks", {}).items() if not v)
            st.warning("服务降级：" + failed)
    except Exception as exc:
        show_error(exc)

    st.subheader("会话")
    if st.button("＋ 新建会话", use_container_width=True):
        try:
            session = client.create_session()
            st.session_state.session_id = session["id"]
            st.session_state.messages = []
            st.rerun()
        except Exception as exc:
            show_error(exc)

    try:
        sessions = client.list_sessions()
    except Exception:
        sessions = []
    titles = {session["id"]: session["title"] for session in sessions}
    if titles:
        current = st.session_state.session_id
        options = list(titles)
        index = options.index(current) if current in options else 0
        selected = st.selectbox(
            "选择会话", options, index=index, format_func=lambda value: titles[value]
        )
        if selected != st.session_state.session_id:
            try:
                loaded_messages = client.messages(selected)
                st.session_state.session_id = selected
                st.session_state.messages = loaded_messages
            except Exception as exc:
                show_error(exc)
        if st.button("删除当前会话", use_container_width=True):
            try:
                client.delete_session(selected)
                st.session_state.session_id = None
                st.session_state.messages = []
                st.rerun()
            except Exception as exc:
                show_error(exc)

    st.divider()
    st.subheader("文档")
    flash = st.session_state.pop("upload_flash", None)
    if flash:
        level, text = flash
        getattr(st, level)(text)
    uploaded = st.file_uploader("上传 PDF / Markdown / TXT", type=["pdf", "md", "markdown", "txt"])
    if uploaded is not None and st.button("上传并入库", use_container_width=True):
        try:
            result = client.upload_document(uploaded.name, uploaded.getvalue())
            report = result.get("report", {})
            if report.get("status") == "indexed":
                st.session_state.upload_flash = (
                    "success",
                    f"已入库 {report.get('chunk_count', 0)} 个分块",
                )
            elif report.get("status") == "duplicate":
                st.session_state.upload_flash = ("info", "文件已存在，已跳过")
            else:
                st.session_state.upload_flash = ("error", report.get("error") or "入库失败")
            st.rerun()
        except Exception as exc:
            show_error(exc)

    try:
        documents = client.list_documents()
    except Exception:
        documents = []
    for document in documents:
        with st.expander(f"{document['filename']} · {document['chunk_count']} 块"):
            st.caption(f"状态：{document['status']} · 类型：{document['file_type']}")
            if st.button("重建索引", key=f"reindex-{document['id']}"):
                try:
                    client.reindex_document(document["id"])
                    st.success("索引已重建")
                except Exception as exc:
                    show_error(exc)
            if st.button("删除", key=f"delete-{document['id']}"):
                try:
                    client.delete_document(document["id"])
                    st.rerun()
                except Exception as exc:
                    show_error(exc)

st.title("RAG 知识库问答")
st.caption("回答只依据已入库文档，并标注文件名与页码/行号。")

if st.session_state.session_id is None:
    st.info("请先在左侧新建或选择一个会话。")
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message.get("content") or "")
            if message.get("citations"):
                with st.expander("引用来源"):
                    for citation in message["citations"]:
                        st.markdown(
                            f"**[{citation.get('index')}] {citation.get('source_file')} · "
                            f"{citation.get('page_label')}**\n\n{citation.get('snippet', '')}"
                        )

    prompt = st.chat_input("输入问题，例如：RAG 的文档分块是什么？")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            placeholder = st.empty()
            answer = ""
            citations: list[dict] = []
            refused = False
            errored = False
            try:
                for event, data in client.stream_chat(st.session_state.session_id, prompt):
                    if event == "delta":
                        answer += data.get("text", "")
                        placeholder.markdown(answer + "▌")
                    elif event == "done":
                        answer = data.get("final_text", answer)
                        citations = data.get("citations", [])
                        refused = data.get("refused", False)
                    elif event == "error":
                        errored = True
                        st.error(f"{data.get('code')}: {data.get('message')}")
                if answer:
                    placeholder.markdown(answer)
                if refused:
                    st.warning("依据不足，已拒答。")
                if citations:
                    with st.expander("引用来源"):
                        for citation in citations:
                            st.markdown(
                                f"**[{citation.get('index')}] {citation.get('source_file')} · "
                                f"{citation.get('page_label')}**\n\n{citation.get('snippet', '')}"
                            )
                if not errored or answer:
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "citations": citations,
                        }
                    )
            except Exception as exc:
                show_error(exc)
