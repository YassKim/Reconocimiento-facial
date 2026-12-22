# Sistema de Reconocimiento Facial en Python

## Descripción del proyecto

Este proyecto consiste en el desarrollo de un sistema de reconocimiento facial en tiempo real mediante el uso de Python y técnicas de procesamiento de imágenes y aprendizaje automático.

El sistema permite capturar imágenes de rostros mediante una cámara web, procesarlas para obtener representaciones numéricas (embeddings) y utilizarlas posteriormente para identificar personas previamente registradas.

## Objetivo

Implementar un sistema capaz de detectar, registrar e identificar rostros mediante el procesamiento de imágenes y la comparación de características faciales, aplicando conceptos de programación funcional para organizar las diferentes etapas del proceso.

## Funcionamiento del sistema

El sistema se compone de tres etapas principales:

### 1. Captura de rostros

Mediante el archivo `capturandoRostros.py`, el sistema utiliza la cámara web para capturar imágenes de las personas que se desean registrar.

- Detecta rostros utilizando un clasificador Haar Cascade.
- Convierte los fotogramas a escala de grises para facilitar la detección.
- Recorta y redimensiona los rostros detectados a un tamaño de 150 × 150 píxeles.
- Almacena las imágenes en directorios individuales dentro de la carpeta `Data/`.

El proceso de captura contempla hasta 200 imágenes por persona.

### 2. Entrenamiento y extracción de características

Mediante el archivo `entrenador.py`, se procesan las imágenes almacenadas para obtener sus características faciales.

Se utiliza el modelo preentrenado FaceNet para generar embeddings, que son representaciones numéricas de las características de cada rostro.

Los resultados se almacenan en los siguientes archivos:

- `embeddings.npy`: contiene las representaciones numéricas de los rostros.
- `labels.npy`: almacena las etiquetas asociadas a cada imagen.
- `people_list.npy`: contiene los nombres de las personas registradas.

Estos archivos constituyen los datos que utilizará posteriormente el reconocedor facial.

### 3. Reconocimiento facial en tiempo real

Mediante el archivo `enreconocer.py`, el sistema utiliza la cámara web para detectar rostros y compararlos con los embeddings generados durante el entrenamiento.

El proceso consiste en:

- Detectar rostros en los fotogramas de video.
- Obtener el embedding del rostro detectado mediante FaceNet.
- Comparar su representación numérica con los embeddings almacenados utilizando la distancia euclidiana.
- Identificar a la persona cuando la distancia calculada cumple con el umbral establecido.
- Mostrar el nombre de la persona reconocida o la etiqueta **"Desconocido"** cuando no existe una coincidencia suficientemente cercana.

El sistema utiliza un umbral de comparación de 0.6, de acuerdo con la implementación documentada.

## Tecnologías y herramientas

- **Python:** lenguaje utilizado para desarrollar la aplicación.
- **OpenCV:** procesamiento de imágenes, detección de rostros y captura de video.
- **FaceNet:** extracción de características faciales mediante embeddings.
- **NumPy:** manipulación y almacenamiento de datos numéricos.
- **Keras-FaceNet:** integración del modelo FaceNet.
- **Imutils:** herramientas auxiliares para el procesamiento de imágenes, según su utilización en el proyecto.

Las dependencias y sus versiones correspondientes se encuentran especificadas en `requirements.txt`.

## Estructura del proyecto

```text
reconocimiento-facial/
│
├── Data/
│   └── nombre_persona/
│       ├── rostro_0.jpg
│       ├── rostro_1.jpg
│       └── ...
│
├── capturandoRostros.py
├── entrenador.py
├── enreconocer.py
│
├── embeddings.npy
├── labels.npy
├── people_list.npy
│
├── requirements.txt
├── .gitignore
└── README.md
```

**Nota:** La carpeta `Data/` y los archivos `.npy` se generan y utilizan localmente. No se incluyen en el repositorio debido a que contienen imágenes y representaciones biométricas de las personas registradas.

## Requisitos previos

Antes de ejecutar el proyecto es necesario contar con:

- Python instalado.
- Git instalado.
- Una cámara web funcional.
- Los archivos del proyecto.
- Las dependencias especificadas en `requirements.txt`.

## Instalación y configuración

### 1. Clonar el repositorio

```bash
git clone URL_DEL_REPOSITORIO
```

### 2. Acceder al directorio del proyecto

```bash
cd reconocimiento-facial
```

### 3. Crear el entorno virtual

```bash
python -m venv venv_facial
```

### 4. Activar el entorno virtual

En Windows PowerShell:

```powershell
.\venv_facial\Scripts\Activate.ps1
```

### 5. Actualizar pip

```bash
python -m pip install --upgrade pip
```

### 6. Instalar las dependencias

```bash
python -m pip install -r requirements.txt
```

## Ejecución del sistema

Para utilizar el sistema correctamente, se deben seguir las siguientes etapas en orden:

### Paso 1. Capturar rostros

Ejecutar:

```bash
python capturandoRostros.py
```

Este proceso permitirá registrar las imágenes faciales de las personas que se desean identificar.

### Paso 2. Entrenar el modelo

Una vez que se hayan capturado las imágenes, ejecutar:

```bash
python entrenador.py
```

El programa procesará las imágenes y generará los archivos necesarios para el reconocimiento facial:

- `embeddings.npy`
- `labels.npy`
- `people_list.npy`

### Paso 3. Iniciar el reconocimiento facial

Finalmente, ejecutar:

```bash
python enreconocer.py
```

El sistema abrirá la cámara web y comenzará a detectar e identificar los rostros registrados.

Para finalizar el reconocimiento, presionar la tecla **ESC**.

## Conceptos de programación funcional aplicados

Como parte del desarrollo académico, se incorporaron diferentes conceptos de programación funcional:

- **Recursividad:** utilizada para procesar secuencias de imágenes y fotogramas de video mediante llamadas sucesivas a funciones.
- **Funciones lambda:** permiten definir funciones anónimas para operaciones específicas.
- **Map:** permite aplicar funciones a colecciones de datos sin recurrir directamente a ciclos tradicionales.
- **Funciones puras:** se emplean como enfoque para favorecer la organización y reutilización de operaciones.

Estas técnicas permiten estructurar las etapas de captura, entrenamiento y reconocimiento mediante un enfoque funcional.

## Consideraciones importantes

- Es necesario contar con una cámara web para realizar la captura y el reconocimiento en tiempo real.
- Se recomienda mantener condiciones de iluminación adecuadas durante la captura y el reconocimiento.
- Es necesario registrar previamente a las personas y ejecutar el entrenamiento antes de iniciar el reconocimiento.
- Cuando se agreguen nuevas personas o imágenes, se debe ejecutar nuevamente el entrenador para actualizar los embeddings.
- Los datos faciales deben manejarse de manera responsable y con el consentimiento de las personas registradas.

## Autoras

- Yasseni de Jesús López Chamé.
- Cintia Kimberly Altamirano Cundapí.
