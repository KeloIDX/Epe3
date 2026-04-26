import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Cargar dataset
df = pd.read_csv("dataset.csv")

# Convertir texto a números (tipo_disco)
le = LabelEncoder()
df["tipo_disco"] = le.fit_transform(df["tipo_disco"])

# Variables (X) y objetivo (y)
X = df.drop("falla", axis=1)
y = df["falla"]

# Dividir datos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Definir parámetros
parametros = {
    'n_estimators': [50, 100],
    'max_depth': [None, 5, 10]
}

# Crear GridSearch
grid = GridSearchCV(RandomForestClassifier(), parametros, cv=3)

# Entrenar
grid.fit(X_train, y_train)

# Mejor modelo
modelo = grid.best_estimator_

# Guardar modelo
joblib.dump(modelo, "modelo.pkl")

# Predicciones
y_pred = modelo.predict(X_test)

# Métricas
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("Mejores parámetros:", grid.best_params_)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
print("Modelo entrenado y guardado como modelo.pkl")