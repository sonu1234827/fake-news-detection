# Fake News Detection System

This project is an AI-based Fake News Detection system that classifies news articles as Fake or Real using Natural Language Processing and Machine Learning.

## Features
- TF-IDF based text vectorization
- Logistic Regression classifier
- Flask web application
- Simple and user-friendly UI

## Technologies Used
- Python
- Scikit-learn
- Flask
- NLP (TF-IDF)
- HTML & CSS

## How It Works
1. User enters a news article
2. Text is converted into TF-IDF vectors
3. Logistic Regression model predicts Fake or Real
4. Result is shown on the web interface

## Dataset
Fake and Real News Dataset (Kaggle)

## Future Enhancements
- Integrate BERT for better contextual understanding
- Improve accuracy
- Deploy application online

## How to Run
```bash
pip install -r requirements.txt
python train_model.py
python app.py
