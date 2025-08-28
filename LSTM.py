from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import mysql.connector
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
#####ajout pour la regression lineaire
from sklearn.linear_model import LinearRegression
import joblib
###############################
import os

app = Flask(__name__)

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# 📌 Connexion à la base de données
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",  # change si tu as un mot de passe
        database="bourse"
    )

# 📌 Liste des actions disponibles
def get_stock_names():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SHOW COLUMNS FROM evolcours")
    columns = cursor.fetchall()
    cursor.close()
    conn.close()
    return [col[0] for col in columns if col[0].lower() != 'date']

# 📌 Récupère les données d'une action
def get_stock_data(stock):
    conn = get_db_connection()
    df = pd.read_sql(f"SELECT date, `{stock}` FROM evolcours ORDER BY date", conn)
    df['date'] = pd.to_datetime(df['date'])
    conn.close()
    return df

# 📌 Prépare les données pour le modèle
def prepare_data(df, sequence_length=60):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df[[df.columns[1]]].values)
    X, y = [], []
    for i in range(sequence_length, len(scaled_data) - 5):
        X.append(scaled_data[i-sequence_length:i, 0])
        y.append(scaled_data[i:i+5, 0])
    return np.array(X), np.array(y), scaler

# 📌 Crée un modèle LSTM
def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(50, return_sequences=False, input_shape=input_shape))
    model.add(Dense(5))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

# 📌 Entraîne et sauvegarde le modèle
def train_and_save_model(stock):
    df = get_stock_data(stock)
    X, y, scaler = prepare_data(df)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    model = build_model((X.shape[1], 1))
    model.fit(X, y, epochs=20, batch_size=32, verbose=1)
    model.save(f"{MODEL_DIR}/{stock}_model.h5")
    np.save(f"{MODEL_DIR}/{stock}_scaler.npy", scaler.scale_)
    np.save(f"{MODEL_DIR}/{stock}_min.npy", scaler.min_)

# 📌 Prédiction
def predict_stock(stock):
    df = get_stock_data(stock)
    latest_data = df[[df.columns[1]]].values[-60:]
    scaler = MinMaxScaler()
    scaler.scale_ = np.load(f"{MODEL_DIR}/{stock}_scaler.npy")
    scaler.min_ = np.load(f"{MODEL_DIR}/{stock}_min.npy")
    scaled_latest = scaler.transform(latest_data)
    X_pred = np.reshape(scaled_latest, (1, 60, 1))
    model = load_model(f"{MODEL_DIR}/{stock}_model.h5")
    prediction = model.predict(X_pred)[0]
    prediction = scaler.inverse_transform(prediction.reshape(-1, 1)).flatten()
    return prediction.tolist()

# 📌 Calcul des actions les plus corrélées
def get_correlated_stocks(selected_stock, top_n=5):
    conn = get_db_connection()
    df = pd.read_sql("SELECT * FROM evolcours ORDER BY date", conn)
    conn.close()
    df = df.drop(columns=["date"])
    if selected_stock not in df.columns:
        return []

    corr_series = df.corr()[selected_stock].drop(selected_stock).sort_values(ascending=False)
    return [(stock, round(corr, 2)) for stock, corr in corr_series.head(top_n).items()]

# 📌 Récupération des 60 derniers jours pour l'affichage
@app.route('/history', methods=['POST'])
def history():
    stock = request.form['stock']
    df = get_stock_data(stock)
    last_60 = df.tail(60)
    history_data = {
        "dates": last_60['date'].dt.strftime('%Y-%m-%d').tolist(),
        "values": last_60[last_60.columns[1]].tolist()
    }
    return jsonify(history_data)

# 📌 Page d'accueil
@app.route('/')
def home():
    stocks = get_stock_names()
    return render_template('index.html', stocks=stocks)

# 📌 Route de prédiction
@app.route('/predict', methods=['POST'])
def predict():
    stock = request.form['stock']
    prediction = predict_stock(stock)
    correlated = get_correlated_stocks(stock)
    return jsonify({
        "prediction": prediction,
        "correlated_stocks": correlated
    })

# 📌 Route d'entraînement
@app.route('/train', methods=['POST'])
def train():
    stock = request.form['stock']
    train_and_save_model(stock)
    return jsonify({"message": f"Modèle pour {stock} entraîné avec succès."})

# 📌 Lancer l'application
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
