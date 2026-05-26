import numpy as np
import pandas as pd
import tensorflow as tf


MODEL_PATH = "modelo_ocean.keras"
META_PATH = "modelo_ocean_meta.npz"
DATASET_PATH = "realistic_ocean_climate_dataset.csv"


def cargar_datos(dataset_path=DATASET_PATH):
    data = pd.read_csv(dataset_path)

    data['Objetivo_Binario'] = data['Bleaching Severity'].apply(lambda x: 0 if str(x).strip() == 'None' else 1)
    
    columnas_X = ['Latitude', 'Longitude', 'SST (°C)', 'pH Level', 'Marine Heatwave']
    
    X = data[columnas_X].astype(np.float32).to_numpy()
    y = data['Objetivo_Binario'].astype(np.int32).to_numpy()
    class_names = np.array(["Sano", "Riesgo de Blanqueamiento"])

    return X, y, class_names


def construir_modelo(num_classes, input_dim):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def entrenar_modelo(X, y, epochs=80, batch_size=16):
    rng = np.random.default_rng(seed=42)
    indices = np.arange(X.shape[0])
    rng.shuffle(indices)

    X = X[indices]
    y = y[indices]

    split = max(1, int(0.2 * len(X)))
    X_val, y_val = X[:split], y[:split]
    X_train, y_train = X[split:], y[split:]

    # Se normaliza con estadisticos de entrenamiento para reutilizar en inferencia.
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8

    X_train_norm = (X_train - mean) / std
    X_val_norm = (X_val - mean) / std

    model = construir_modelo(num_classes=len(np.unique(y)), input_dim=X_train_norm.shape[1])
    history = model.fit(
        X_train_norm,
        y_train,
        validation_data=(X_val_norm, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(X_val_norm, y_val, verbose=0)
    print(f"Validacion - loss: {val_loss:.4f}, accuracy: {val_acc:.4f}")

    return model, mean, std, history


def guardar_modelo(
    model,
    mean,
    std,
    class_names,
    model_path=MODEL_PATH,
    meta_path=META_PATH,
):
    model.save(model_path)
    np.savez(meta_path, mean=mean, std=std, class_names=class_names)


def entrenar_y_guardar(
    dataset_path=DATASET_PATH,
    model_path=MODEL_PATH,
    meta_path=META_PATH,
):
    X, y, class_names = cargar_datos(dataset_path)
    model, mean, std, _ = entrenar_modelo(X, y)
    guardar_modelo(model, mean, std, class_names, model_path, meta_path)
    print(f"Modelo guardado en: {model_path}")
    print(f"Metadatos guardados en: {meta_path}")


if __name__ == "__main__":
    entrenar_y_guardar()




