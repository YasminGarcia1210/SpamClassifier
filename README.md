# 🔮 Clasificador Universal de Spam

¡Bienvenido al **Clasificador Universal de Spam**! Una herramienta inteligente diseñada para detectar mensajes no deseados en **cualquier idioma**.

Este proyecto utiliza Inteligencia Artificial y Procesamiento de Lenguaje Natural (NLP) para analizar mensajes de texto y determinar si son legítimos ("Ham") o Spam, con una interfaz moderna y fácil de usar.

---

## 🏗️ Infraestructura y Tecnologías

Este proyecto ha sido construido utilizando un stack tecnológico robusto y eficiente:

*   **🐍 Python 3.x**: El lenguaje base para todo el desarrollo.
*   **🧠 Scikit-Learn**: Para el entrenamiento del modelo de Machine Learning (Naive Bayes).
*   **🐼 Pandas**: Para la manipulación y análisis de datos.
*   **🌐 Streamlit**: Para crear la interfaz web interactiva y moderna.
*   **🗣️ Deep Translator**: Para la capa de traducción automática, permitiendo soporte multilingüe.
*   **💾 Joblib**: Para la serialización y guardado de los modelos entrenados.

---

## ✨ Características Principales

*   **🌍 Soporte Multilingüe**: Escribe en Español, Francés, Alemán, etc. El sistema traduce automáticamente al inglés para su análisis.
*   **📂 Análisis por Lotes**: Sube archivos CSV o TXT para clasificar cientos de mensajes en segundos.
*   **🎨 Interfaz Premium**: Diseño "Dark Mode" con estética Cyberpunk (tonos morados y azules) para una mejor experiencia de usuario.
*   **📊 Métricas en Tiempo Real**: Visualiza la confianza del modelo en cada predicción.

---

## 🚀 Instalación y Uso

Sigue estos pasos para ejecutar el proyecto en tu máquina local:

### 1. Clonar o Descargar
Asegúrate de tener la carpeta del proyecto en tu equipo.

### 2. Instalar Dependencias
Abre tu terminal en la carpeta del proyecto y ejecuta:
```bash
pip install -r requirements.txt
```

### 3. Ejecutar la Aplicación
Lanza la interfaz web con el siguiente comando:
```bash
streamlit run src/app.py
```
¡Listo! La aplicación se abrirá automáticamente en tu navegador (usualmente en `http://localhost:8501`).

---

## 📂 Estructura del Proyecto

```
SpamClassifier/
├── 📂 data/              # Contiene el dataset de entrenamiento (spam.csv)
├── 📂 models/            # Modelos entrenados (.pkl) y vectorizadores
├── 📂 src/               # Código fuente
│   ├── app.py            # Aplicación principal de Streamlit
│   └── train_model.py    # Script de entrenamiento del modelo
├── 📄 requirements.txt   # Lista de dependencias
└── 📄 README.md          # Documentación del proyecto
```

---
*Desarrollado con ❤️ e IA.*
