# 🤖 AI Text Classification Dashboard

An interactive Streamlit app for text classification using a scikit-learn pipeline (TF-IDF + Logistic Regression).

## ✨ Features

- Paste or type any text
- See predicted class + confidence
- Visual probability bar chart
- Clean, responsive UI (Streamlit)

## 🛠 Tech Stack

- Python
- scikit-learn
- Streamlit
- NumPy, Pandas, Matplotlib

## 🚀 How to Run

```bash
git clone <your-repo-url>
cd amazon-sentiment-dashboard
python -m venv venv
venv\Scripts\activate            # (Windows)
# source venv/bin/activate       # (Linux/Mac)
pip install -r requirements.txt
python src/train_model.py        # train model (first time)
streamlit run app.py
