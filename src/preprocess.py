import pandas as pd
#pandas de xu ly excel va lam viec voi dataframe

from pyvi import ViTokenizer
#nhap ViTokenizer de tach van ban tieng Viet

from sklearn.feature_extraction.text import TfidfVectorizer
#nhap TfidfVectorizer de vector hoa van ban

import pickle
#nhap pickle de luu vectorizer

#ham xu ly truoc van ban tieng Viet
def preprocess_text(text):
    """Tiền xử lý văn bản tiếng Việt: tách từ và chuyển thành chữ thường."""
    if isinstance(text, str):
        return ViTokenizer.tokenize(text.lower())
    return ""

def load_and_preprocess_data(train_path, test_path):
    """Đọc và tiền xử lý dữ liệu từ file Excel."""
    # Đọc dữ liệu
    train_df = pd.read_excel(train_path)
    test_df = pd.read_excel(test_path)

    # Loại bỏ giá trị NaN trong cột Comment và Rating
    train_df = train_df.dropna(subset=['Comment', 'Rating'])
    test_df = test_df.dropna(subset=['Comment'])

    # Tiền xử lý văn bản
    train_df['Comment'] = train_df['Comment'].apply(preprocess_text)
    test_df['Comment'] = test_df['Comment'].apply(preprocess_text)

    # Vector hóa văn bản
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(train_df['Comment'])
    y_train = train_df['Rating']
    X_test = vectorizer.transform(test_df['Comment'])

    # Lưu vectorizer để sử dụng sau này
    with open('src/vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    # mở ở chế độ nhị phân wb = write binary
    # with để tự động đóng file
    # pickle là thư viện trong python để tuần tự hóa (serialize) đối tượng python 
    

    

    # In số lượng NaN trong Rating để kiểm tra
    print("Số lượng NaN trong Rating:", train_df['Rating'].isna().sum())

    return X_train, y_train, X_test, test_df

if __name__ == "__main__":
    # Đường dẫn file
    train_path = 'data/train.xlsx'
    test_path = 'data/test.xlsx'

    # Tiền xử lý dữ liệu
    X_train, y_train, X_test, test_df = load_and_preprocess_data(train_path, test_path)
    print("Dữ liệu huấn luyện:", X_train.shape)
    print("Dữ liệu kiểm tra:", X_test.shape)