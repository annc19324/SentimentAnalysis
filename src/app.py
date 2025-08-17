import streamlit as st
import pandas as pd
import pickle
from preprocess import preprocess_text

st.title("Sentiment Analysis for Vietnamese Food Reviews")

# Tải mô hình và vectorizer
model = pickle.load(open('src/model.pkl', 'rb'))
vectorizer = pickle.load(open('src/vectorizer.pkl', 'rb'))

# Nhập bình luận
comment = st.text_area("Nhập bình luận (tiếng Việt):")
if st.button("Dự đoán"):
    if comment:
        # Tiền xử lý và dự đoán
        comment_processed = preprocess_text(comment)
        comment_vec = vectorizer.transform([comment_processed])
        prediction = model.predict(comment_vec)[0]
        st.write("Kết quả:", "Tích cực" if prediction == 1 else "Tiêu cực")
    else:
        st.write("Vui lòng nhập bình luận!")