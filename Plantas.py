import os
import random
import numpy as np
import pandas as pd
import wandb
from wandb.integration.keras import WandbMetricsLogger, WandbModelCheckpoint

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.impute import SimpleImputer
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Inicialización de WandB 
wandb.init(project="deteccion_enfermedad_plantas", config={
    'batch_size': 32,
    'epochs': 80,
    'learning_rate': 1e-3,
    'dropout_rate': 0.3,
    'hidden_layers': [128, 64],
})
config = wandb.config

#  Reproducibilidad 
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

#  Cargar datos 
CSV_PATH = r"C:\Users\tecpa\OneDrive\Escritorio\Redes Neuronales\Concurso 2\sample_submission.csv"  

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"No se encontró el archivo '{CSV_PATH}'.")

df = pd.read_csv(CSV_PATH)
print('Shape original:', df.shape)

#  Identificación del target 

POSSIBLE_TARGETS = [c for c in df.columns if 'disease' in c.lower() or 'sick' in c.lower() or 'ill' in c.lower() or 'enferma' in c.lower()]
if len(POSSIBLE_TARGETS) == 0:
    target_col = df.columns[-1]
else:
    target_col = POSSIBLE_TARGETS[0]

print(f"Columna objetivo detectada: {target_col}")


if df[target_col].dtype == 'O':
    df[target_col] = df[target_col].map({'Yes':1,'No':0,'yes':1,'no':0,'Enferma':1,'Sana':0})
df[target_col] = df[target_col].astype(int)

X = df.drop(columns=[target_col])
y = df[target_col]

#  Columnas numéricas y categóricas 
num_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object','category','bool']).columns.tolist()

num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)
])

#  División 70% entrenamiento / 30% prueba 
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    random_state=SEED,
    stratify=y
)

# Ajustar y transformar solo con entrenamiento
preprocessor.fit(X_train)
X_train_proc = preprocessor.transform(X_train)
X_test_proc = preprocessor.transform(X_test)

#  Modelo 
def make_model(input_dim, hidden_units=[128,64], dropout_rate=0.3, lr=1e-3):
    model = keras.Sequential()
    model.add(layers.Input(shape=(input_dim,)))
    for units in hidden_units:
        model.add(layers.Dense(units, activation='relu'))
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(1, activation='sigmoid'))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

input_shape = X_train_proc.shape[1]
model = make_model(input_shape, config.hidden_layers, config.dropout_rate, config.learning_rate)

#  Callbacks 
early = keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

#  Entrenamiento 
history = model.fit(
    X_train_proc, y_train,
    validation_split=0.2,  # usa parte del entrenamiento para validación
    epochs=config.epochs,
    batch_size=config.batch_size,
    callbacks=[
        early,
        WandbMetricsLogger(log_freq='epoch'),
        WandbModelCheckpoint("model.keras")
    ],
    verbose=1
)

#  Evaluación final en TEST 
test_loss, test_acc = model.evaluate(X_test_proc, y_test, verbose=0)
print(f"\nEvaluación final en TEST -- Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")
wandb.log({"test_loss": test_loss, "test_accuracy": test_acc})

# Reporte 
y_pred = (model.predict(X_test_proc) >= 0.5).astype(int)
print("\nReporte de Clasificación (TEST):")
print(classification_report(y_test, y_pred))
print("\nMatriz de Confusión (TEST):")
print(confusion_matrix(y_test, y_pred))

#  Cierre WandB 
wandb.finish()
print("\nEntrenamiento completo.")
