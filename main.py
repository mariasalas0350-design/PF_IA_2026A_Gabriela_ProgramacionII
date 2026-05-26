import random
import time

import predict
import trainer

MODEL_PATH = "modelo_ocean.keras"
META_PATH = "modelo_ocean_meta.npz"

def medicion_sensores():

    latitude = random.uniform(-25.0, 25.0)       
    longitude = random.uniform(-180.0, 180.0)
    sst = random.uniform(24.0, 34.0)             
    ph_level = random.uniform(7.5, 8.5)          
    marine_heatwave = float(random.choice([0, 1]))

    return latitude, longitude, sst, ph_level, marine_heatwave

def interfaz_prediccion_desde_sensores():
    print("\n Monitoreo en tiempo real: Predicción de Blanqueamiento de Coral")

    while True:
        
        lat, lon, sst, ph, heatwave = medicion_sensores() 
        
        resultado = predict.predecir([lat, lon, sst, ph, heatwave])

        print("\n Sensores de Condiciones Oceánicas:")
        print(f"Ubicación (Lat, Lon): {lat:.4f}, {lon:.4f}")
        print(f"Temperatura del Mar (SST): {sst:.2f} °C")
        print(f"Nivel de pH: {ph:.2f}")
        print(f"¿Ola de Calor Marina?: {'SÍ' if heatwave == 1.0 else 'NO'}")

        print("\n Diagnóstico de la Red Neuronal:")
        print("Estado del Coral:", resultado["etiqueta"])
        print("Confianza:", f"{resultado['confianza'] * 100:.2f}%")
        
        time.sleep(2) # Espera 2 segundos antes de la siguiente simulación


def main():
    cargado = predict.cargar_modelo_y_meta(model_path=MODEL_PATH, meta_path=META_PATH)

    if cargado is None:
        print("No existe modelo entrenado. Entrenando nuevo modelo...")
        trainer.entrenar_y_guardar(model_path=MODEL_PATH, meta_path=META_PATH)
    else:
        print("Modelo y metadatos cargados exitosamente.")

    interfaz_prediccion_desde_sensores()


if __name__ == "__main__":
    main()