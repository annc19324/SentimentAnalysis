import pandas as pd

# pip install pyvi de su dung
from pyvi import ViTokenizer

# hàm xử lý trước văn bản tiếng việt
def process_text(text):
    if isinstance(text, str):
        return ViTokenizer.tokenize(text.lower())
    return ""

def load_and_preprocess_data(train_path, test_path):
    #doc du lieu tu file excel
    train_df = pd.read_excel(train_path)
    test_df = pd.read_excel(test_path)

    #loai bo gia tri NaN
    train_df.dropna(subset=["Comment", "Rating"], inplace=True)
    test_df.dropna(subset=["Comment"], inplace=True)

    #tien xu ly van ban
    train_df["Comment"] = train_df["Comment"].apply(process_text)
    test_df["Comment"] = test_df["Comment"].apply(process_text)

    #vector hoa TF-IDF
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(train_df["Comment"])
    y_train = train_df["Rating"]
    X_test = vectorizer.transform(test_df["Comment"])

    #luu vectorizer
    import pickle
    with open('src/vectorizer.plk', 'wb') as f:
        pickle.dump(vectorizer, f)
        



if __name__ == "__main__":
    train_path = 'data/train.xlsx'
    test_path = 'data/test.xlsx'




