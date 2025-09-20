import streamlit as st
from modules.ai_engine import chat_with_ai

def chat_ui():
    st.title("🎓 College AI Chat Assistant (Groq Powered)")
    st.write("Ask me anything about **admissions, scholarships, eligibility, hostel, fees, or placements.**")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # Show chat history
    for role, msg in st.session_state["messages"]:
        with st.chat_message(role):
            st.markdown(msg)

    # Chat input like ChatGPT
    user_input = st.chat_input("Type your question here...")
    if user_input:
        # Store user message
        st.session_state["messages"].append(("user", user_input))

        # Get AI response from Groq
        ai_response = chat_with_ai(user_input)

        # Store AI response
        st.session_state["messages"].append(("assistant", ai_response))

        # Display AI response
        with st.chat_message("assistant"):
            st.markdown(ai_response)
    
