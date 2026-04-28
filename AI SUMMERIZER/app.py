import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("t5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
    return tokenizer, model

tokenizer, model = load_model()

st.title("📚 AI Text Summarization System")

user_input = st.text_area("Enter your notes here:")

if st.button("Generate Summary"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        inputs = tokenizer.encode("summarize: " + user_input, return_tensors="pt", max_length=512, truncation=True)
        summary_ids = model.generate(inputs, max_length=60,
min_length=20, length_penalty=2.0, num_beams=4)
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

        st.subheader("Summary:")
        st.success(summary)