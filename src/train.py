from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
from preprocess import load_and_preprocess_data

def train_perceptron(X_train, y_train):
    """Huấn luyện mô hình Perceptron."""
    # Chia dữ liệu train/validation
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )

    # Huấn luyện mô hình
    perceptron = Perceptron(max_iter=1000, tol=1e-3, random_state=42)
    perceptron.fit(X_train_split, y_train_split)

    # Đánh giá trên tập validation
    y_pred_val = perceptron.predict(X_val)
    print("Validation Accuracy:", accuracy_score(y_val, y_pred_val))

    # Lưu mô hình
    with open('src/model.pkl', 'wb') as f:
        pickle.dump(perceptron, f)

    return perceptron

if __name__ == "__main__":
    # Đường dẫn file
    train_path = 'data/train.xlsx'
    test_path = 'data/test.xlsx'

    # Tiền xử lý dữ liệu
    X_train, y_train, _, _ = load_and_preprocess_data(train_path, test_path)

    # Huấn luyện mô hình
    perceptron = train_perceptron(X_train, y_train)