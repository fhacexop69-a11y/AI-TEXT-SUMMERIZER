import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


@st.cache_resource
def load_model():
    with st.spinner("Loading AI model... please wait (first time only)"):
        tokenizer = AutoTokenizer.from_pretrained("t5-small")
        model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
    return tokenizer, model

tokenizer, model = load_model()


if "history" not in st.session_state:
    st.session_state.history = []


st.title("📚 AI Text Summarization System")

st.write("This system summarizes long academic text into short, meaningful summaries using AI.")
st.info("Tip: Use 5–10 lines of input text for best results.")

user_input = st.text_area("Enter your notes here:", height=200)


if st.button("Generate Summary"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        with st.spinner("Generating summary..."):
            inputs = tokenizer.encode(
                "summarize: " + user_input,
                return_tensors="pt",
                max_length=512,
                truncation=True
            )

            summary_ids = model.generate(
                inputs,
                max_length=60,
                min_length=20,
                length_penalty=2.0,
                num_beams=4
            )

            summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

            # Save to history
            st.session_state.history.append({
                "input": user_input,
                "summary": summary
            })

            st.subheader("📌 Summary:")
            st.success(summary)

-
if st.button("Clear History"):
    st.session_state.history = []


st.subheader("📜 History")

if st.session_state.history:
    for i, item in enumerate(reversed(st.session_state.history)):
        st.markdown(f"**Input {i+1}:** {item['input'][:100]}...")
        st.markdown(f"**Summary:** {item['summary']}")
        st.markdown("---")
else:
    st.write("No history yet.")