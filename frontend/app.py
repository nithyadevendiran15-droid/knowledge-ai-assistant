
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/chat"

st.set_page_config(
    page_title="Knowledge AI Assistant",
    page_icon=":books:"
)

st.title(":books: Knowledge AI Assistant")
st.caption("Ask questions about the PDF documents indexed in the knowledge base.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your documents...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating an answer..."):
            try:
                response = requests.post(
                    API_URL,
                    json={"question": question},
                    timeout=180
                )
                response.raise_for_status()

                result = response.json()
                answer = result.get("answer", "No answer returned.")

                st.markdown(answer)

                sources = result.get("sources", [])

                if sources:
                    with st.expander("View retrieved sources"):
                        for item in sources:
                            st.write(
                                f"File: {item.get('source')} | "
                                f"Page: {item.get('page')}"
                            )

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

            except requests.RequestException as exc:
                st.error(
                    "Could not reach the API. "
                    "Start the FastAPI server and try again."
                )
                st.caption(str(exc))
