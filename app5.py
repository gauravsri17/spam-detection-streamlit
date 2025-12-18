import streamlit as st
import pickle

with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

st.set_page_config(page_title="Spam Detector")

st.title("Spam Detection App")
st.write("Enter an SMS/message below to check whether it is Spam or Ham.")

user_input = st.text_area("Enter message", "")

if st.button("Check Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message")
    else:
        msg_tfidf = vectorizer.transform([user_input])
        prediction = model.predict(msg_tfidf)[0]
        proba = model.predict_proba(msg_tfidf)[0]

        if prediction == 1:
            st.error("This is a SPAM message")
        else:
            st.success("This is a HAM (Not Spam) message")

        st.write("Prediction Confidence")
        st.write(f"Ham: {proba[0]*100:.2f}%")
        st.write(f"Spam: {proba[1]*100:.2f}%")

st.markdown("---")
st.markdown("Built by Gaurav | Spam Detection using ML")