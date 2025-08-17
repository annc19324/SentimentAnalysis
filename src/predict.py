import pandas as pd
import pickle
from preprocess import preprocess_text

def predict(test_path, model_path='src/model.pkl', vectorizer_path='src/vectorizer.pkl'):
    """Dự đoán cảm xúc trên tập test và lưu kết quả."""
    # Tải mô hình và vectorizer
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)

    # Đọc và tiền xử lý dữ liệu test
    test_df = pd.read_excel(test_path)
    test_df = test_df.dropna(subset=['Comment'])
    test_df['Comment'] = test_df['Comment'].apply(preprocess_text)
    X_test = vectorizer.transform(test_df['Comment'])

    # Dự đoán
    y_test_pred = model.predict(X_test)

    # Lưu kết quả vào cột Predicted_Rating
    test_df['Predicted_Rating'] = y_test_pred
    test_df.to_excel('data/test_predicted.xlsx', index=False)
    print("Kết quả đã được lưu vào data/test_predicted.xlsx")

if __name__ == "__main__":
    test_path = 'data/test.xlsx'
    predict(test_path)