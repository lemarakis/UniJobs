import asyncio
import streamlit as st
import langchain_mcp_agent


def run_async(coro):
    return asyncio.run(coro)


def init_session():
    if "messages" not in st.session_state:
        st.session_state["messages"] = []


def main():
    st.set_page_config(
        page_title="Jobs Agent",
        layout="centered"
    )

    init_session()

    st.title("Jobs Agent")

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Π.χ. Βρες θέσεις Python στην Αθήνα")

    if user_query:
        st.session_state["messages"].append(
            {
                "role": "user",
                "content": user_query
            }
        )

        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Αναζήτηση..."):
                answer = run_async(
                    langchain_mcp_agent.ask_agent_with_history(
                        st.session_state["messages"]
                    )
                )

                st.markdown(answer)

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": answer
            }
        )


if __name__ == "__main__":
    main()
