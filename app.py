import streamlit as st
#from src.sbert_model import SBERTModel
from src.cross_encoder_model import CrossEncoderModel


# def load_threshold():
#     try:
#         with open("best_threshold.txt", "r") as f:
#             return float(f.read())
#     except:
#         return 0.75  # fallback

# Load model once
@st.cache_resource
# def load_model():
#     return SBERTModel()

def load_model():
    return CrossEncoderModel()

model = load_model()

st.title("🧠 Paraphrase Detection & Semantic Similarity")

st.write("Enter two sentences to check similarity and paraphrase detection.")

# Input
sentence1 = st.text_input("Sentence 1")
sentence2 = st.text_input("Sentence 2")

if st.button("Check Similarity"):
    if sentence1 and sentence2:
        #score = model.similarity(sentence1, sentence2)
        score = model.model.predict([(sentence1, sentence2)])[0]


        # Threshold for paraphrase
        # threshold = load_threshold()
        # is_para = score > threshold
        

        st.subheader("🔍 Results")

        st.write(f"**Similarity Score:** {score:.4f}")

        if score > 0.8:
            st.success("🔥 Strong Paraphrase")
            st.write("High confidence — sentences mean the same")

        elif score > 0.6:
            st.success(" Paraphrase")
            st.write("Similarity, but meaning may slightly differ")

        elif score > 0.5:
            st.warning("Weak Paraphrase")
            st.write("Some similarity, but meaning may differ")

        else:
            st.error("❌ Not Paraphrase")
            st.write("Sentences have different meaning")

    else:
        st.warning("Please enter both sentences!")










    # Advanced features: for uniqueness we will make it mlops and deploy on jenkins and all 