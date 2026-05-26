# PF_IA_2026A_Gabriela_ProgramacionII
Este es un proyecto con fines didácticos y de uso general para la materia de Programación II del CUGDL. Se implementa una base de datos de elección libre. Uso e implementación de AA

# Sistema de prediccion de blanqueamiento de corales

Diseñado e implementado por una red neural de aprendizaje automatico supervisado por medio de TensorFlow.

Requerimientos especiales:

- Tener instalada la versión 3.11 de Python.

Ejecución del proyecto:

1.- Creamos un entorno virtual con la versión 3.11 de python (si o si lo requiere tensorflow).
2.- Ejecutamos el comando: pip install -r requirements.txt para instalar dependencias en el proyecto.
3.- Ejecutar el comando py main.py para ejecutar el proyecto.

Caracteristicas:

- Se entrena la red desde un archivo .csv con 5 campos a manipular:  Latitude, Longitude, SST (°C), pH Level y Bleaching Severity.
Siendo esta ultima la variable que vamos a predecir, esto debido a que es una muy buena variable para entrenar nuestra red, ademas de eso, en la descripcion del dataset se sugiere que se use esta variable, por lo que tambien es este el motivo de la seleccion. 

- Por medio de TensorFlow y Keras se crea un modelo predictivo del campo "Etiqueta".
- El archivo trainer.py crea dicho modelo a traves de las funciones: 
    - cargar_datos()
    - construir_modelo()
    - entrenar_modelo()
    - guardar_modelo()
    - entrenar_y_guardar()

- La red neural utiliza un archivo extension .npz como un complemento de metadatos optimizados en arreglos para mayor precision en la prediccion.

- Despues de las fases de carga de datos, entrenamiento y guardado, el sistema arroja dos archivos:
    - modelos_ocean.keras
    - modelo_ocean_meta.npz

- Los archivos anteriores son leidos por el archivo main.py donde existen los metodos para predecir; es decir la logica de construccion del modelo se encuentra en el trainer.py y la implementación de dicho modelo la lleva a cabo el main.py.

- En main.py se encuentra una funcion que simula la lectura de los 4 sensores que son leidos por la funcion predictiva del sistema desde los archivos arrojados en las fases previas. Este método imprime las mediciones desde los sensores y la etiqueta que les asigno segun su entrenamiento.
