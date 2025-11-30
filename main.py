import os
import streamlit as st
import time
import google.generativeai as genai
from dotenv import load_dotenv
from typing import List, Dict, Generator

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

from hermes.agent import HermesAgent, CEInfo, ResultType


# --- 1. CONFIGURATION AND MAIN HANDLER AREA ---

# Set up the Streamlit page (always runs first)
st.set_page_config(page_title="Hermes Agent", layout="wide")
st.title("🤖 Hermes Agent")

# URLs for avatars (can be changed)
USER_AVATAR = "https://placehold.co/40x40/007AFF/ffffff?text=U"
ASSISTANT_AVATAR = "https://placehold.co/40x40/808080/ffffff?text=A"

# --- 2. HANDLER FUNCTIONS (TO BE DEVELOPED) ---


def initialize_agent_client() -> HermesAgent:

    hermes_agent = HermesAgent(
        csv_path=os.getenv("DATA_PATH", "data/shipment_1000.csv")
    )
    return hermes_agent


def get_gemini_response(
    client: HermesAgent, prompt: str, history: List[Dict]
) -> Generator[CEInfo, None, None]:
    """
    [TO BE FILLED]: Function to send the prompt and conversation history to the Gemini API,
    and return a structured response (text and optional image path).

    Parameters:
    - client: The initialized Gemini Client object.
    - prompt: The user's latest message.
    - history: The entire chat history (used to maintain context).

    1. Build the payload: Use `history` and `prompt` to create `contents`.
    2. Call the API: `response = client.models.generate_content(...)`
    3. **Crucial:** Your code must parse the LLM's response (which could be JSON)
       to extract the final descriptive text AND the path/URL to the generated image file.
    4. Return a dictionary: `return {'text': final_text, 'image_path': image_url}`

    """

    return client.generate_response(prompt)


def stream_text(text: str, placeholder, delay: float = 0.01):
    """Stream text character by character into a placeholder."""
    displayed = ""
    for char in text:
        displayed += char
        placeholder.markdown(displayed + "▌")
        time.sleep(delay)
    placeholder.markdown(displayed)  # remove cursor


# --- 3. MAIN CHATBOT LOGIC ---

# Initialize client and chat history if not already in session state
if "agent_client" not in st.session_state:
    st.session_state.agent_client = initialize_agent_client()

if "messages" not in st.session_state:
    # Chat history is stored as a list of dicts: [{"role": "user/assistant", "content": "..."}]
    st.session_state.messages = []

# --- RENDER CHAT HISTORY ---
for message in st.session_state.messages:
    avatar = ASSISTANT_AVATAR if message["role"] == "assistant" else USER_AVATAR

    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message.get("image_path"):
            st.image(message["image_path"])

# User input processing loop
if prompt := st.chat_input("Enter your message..."):

    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)

    # Assistant response area
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):

        full_text = ""
        image_path_to_save = None
        placeholder = st.empty()

        try:
            # Generator for step-by-step execution
            generator = get_gemini_response(
                st.session_state.agent_client, prompt, st.session_state.messages
            )

            for ce_info in generator:
                if isinstance(ce_info, CEInfo):

                    # If we don't have  result, just don't print anything
                    if (
                        ce_info.result_type == ResultType.NONE
                        or ce_info.step_num == "eval"
                    ):
                        continue

                    # --- Step Explanation ---
                    if ce_info.step_explain:
                        st.markdown("### Explanation")
                        explanation_ph = st.empty()
                        stream_text(ce_info.step_explain, explanation_ph)

                    # --- Step Result ---
                    if ce_info.result_type == ResultType.TEXT and ce_info.step_result:
                        result_ph = st.empty()

                        stream_text(ce_info.step_result, result_ph)

                    elif (
                        ce_info.result_type == ResultType.DATAFRAME
                        and ce_info.step_result is not None
                    ):
                        st.markdown("### DataFrame")
                        st.dataframe(ce_info.step_result)

                    elif (
                        ce_info.result_type == ResultType.IMAGE
                        and ce_info.step_result is not None
                    ):
                        st.markdown("### Chart")
                        st.image(ce_info.step_result, caption="Generated Chart")
                time.sleep(0.1)

        except Exception as e:
            error_msg = f"⚠️ Error during execution: {e}"
            st.error(error_msg)
            full_text = error_msg

    # Save assistant message to history
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_text,
            "image_path": image_path_to_save,
        }
    )
