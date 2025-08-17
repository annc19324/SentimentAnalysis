pip install -r requirements.txt
pip install streamlit: them giao dien ng dung


Sentiment Analysis Project

This project implements a sentiment analysis model to classify Vietnamese food reviews as positive (1) or negative (0) using a Perceptron model.

Directory Structure





data/: Contains input data (train.xlsx, test.xlsx) and output (test_predicted.xlsx).



src/: Contains Python scripts for preprocessing, training, and prediction.



requirements.txt: Lists required Python libraries.

Requirements

Install required libraries:

pip install -r requirements.txt

How to Run





Place train.xlsx and test.xlsx in the data/ folder.



Run preprocessing and check data:

python src/preprocess.py



Train the Perceptron model:

python src/train.py



Predict on test data:

python src/predict.py



Check results in data/test_predicted.xlsx.

Expected Output





The model will predict sentiment (1: positive, 0: negative) for reviews in test.xlsx.



Results are saved in data/test_predicted.xlsx with a new column Predicted_Rating.