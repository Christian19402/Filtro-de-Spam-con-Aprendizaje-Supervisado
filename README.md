# Filtro de Spam con Aprendizaje Supervisado

## Problemática

El correo electrónico se ha convertido en uno de los medios de comunicación más utilizados en el mundo moderno. Sin embargo, junto con su popularidad, ha surgido un problema significativo: el **correo no deseado (spam)**. Los correos spam representan una amenaza tanto para la productividad de los usuarios como para la seguridad de sus sistemas, ya que pueden contener:

- **Publicidad no solicitada**: Ofertas comerciales agresivas y engañosas
- **Phishing**: Intentos de robo de información personal y credenciales
- **Malware**: Archivos adjuntos maliciosos que pueden comprometer la seguridad
- **Estafas**: Promesas falsas de premios, herencias o oportunidades de negocio

El volumen de spam es abrumador: según estudios recientes, más del 50% del tráfico de correo electrónico mundial consiste en mensajes no deseados. Filtrar manualmente estos correos es inviable, por lo que se requiere una solución automatizada que pueda clasificar correos como spam o legítimos (ham) de manera eficiente y precisa.

## Solución

Este proyecto implementa un **filtro de spam basado en aprendizaje supervisado** utilizando el algoritmo **Naive Bayes**. El sistema aprende a distinguir entre correos spam y legítimos analizando el contenido textual de los mensajes y las frecuencias de palabras características de cada clase.

### Características principales:

1. **Interfaz gráfica intuitiva**: GUI moderna y fácil de usar con tkinter
2. **Clasificación automática**: El sistema puede clasificar nuevos correos sin intervención humana
3. **Aprendizaje supervisado**: Se entrena con correos previamente etiquetados como spam o ham
4. **Procesamiento de texto**: Preprocesa y tokeniza el texto para extraer características relevantes
5. **Modelo probabilístico**: Utiliza probabilidades condicionales para tomar decisiones
6. **Persistencia**: El modelo entrenado puede guardarse y cargarse para uso futuro
7. **Visualización de resultados**: Muestra probabilidades y estadísticas de manera clara

## Explicación de la Solución

### Fundamentos Teóricos

El filtro implementado se basa en el **clasificador Naive Bayes**, un algoritmo de aprendizaje supervisado que utiliza el teorema de Bayes para la clasificación probabilística. Este enfoque está ampliamente documentado en el libro "Artificial Intelligence: A Modern Approach" (Russell & Norvig, 2020).

#### Teorema de Bayes

El teorema de Bayes establece que:

\[
P(clase | palabras) = \frac{P(palabras | clase) \cdot P(clase)}{P(palabras)}
\]

Para clasificar un correo, necesitamos calcular la probabilidad de que pertenezca a cada clase (spam o ham) dado su contenido textual.

#### Suposición de Independencia (Naive)

El clasificador Naive Bayes asume que las palabras en un correo son independientes entre sí, dada la clase. Aunque esta suposición es simplificadora (las palabras en un texto real no son completamente independientes), permite calcular la probabilidad conjunta como el producto de probabilidades individuales:

\[
P(palabra_1, palabra_2, ..., palabra_n | clase) = \prod_{i=1}^{n} P(palabra_i | clase)
\]

Esta suposición, aunque "naive" (ingenua), funciona sorprendentemente bien en la práctica para clasificación de texto.

#### Modelo de Clasificación

Para clasificar un nuevo correo, el algoritmo:

1. **Preprocesa el texto**: Convierte a minúsculas, tokeniza y limpia el texto
2. **Calcula probabilidades a posteriori**: Para cada clase (spam/ham), calcula:
   \[
   P(clase | palabras) \propto P(clase) \cdot \prod_{i} P(palabra_i | clase)
   \]
3. **Selecciona la clase**: Elige la clase con mayor probabilidad

#### Suavizado de Laplace

Para evitar el problema de probabilidad cero cuando una palabra no aparece en el conjunto de entrenamiento de una clase, se utiliza **suavizado de Laplace** (también conocido como add-one smoothing):

\[
P(palabra | clase) = \frac{count(palabra, clase) + \alpha}{total\_palabras\_clase + \alpha \cdot |vocabulario|}
\]

donde \(\alpha = 1\) es el parámetro de suavizado.

### Arquitectura del Sistema

El proyecto está organizado en los siguientes módulos:

#### 1. `spam_filter.py` - Clasificador Principal

Contiene la clase `SpamFilter` que implementa:
- **Preprocesamiento**: Tokenización y limpieza de texto
- **Entrenamiento**: Construcción del modelo a partir de datos etiquetados
- **Predicción**: Clasificación de nuevos correos
- **Persistencia**: Guardado y carga del modelo

#### 2. `data_loader.py` - Gestión de Datos

Proporciona funciones para:
- Cargar datos de entrenamiento (conjunto de correos etiquetados)
- Dividir datos en conjuntos de entrenamiento y prueba

#### 3. `evaluation.py` - Evaluación del Modelo

Implementa métricas de evaluación:
- **Accuracy (Precisión)**: Proporción de predicciones correctas
- **Precision**: De los correos clasificados como spam, ¿cuántos eran realmente spam?
- **Recall**: De todos los spam reales, ¿cuántos detectamos?
- **F1-Score**: Media armónica de precision y recall

#### 4. `train.py` - Script de Entrenamiento

Script principal para:
- Entrenar el clasificador con datos etiquetados
- Evaluar el rendimiento del modelo
- Guardar el modelo entrenado

#### 5. `predict.py` - Script de Predicción

Permite usar el modelo entrenado para:
- Clasificar nuevos correos individuales
- Obtener probabilidades de clasificación

### Flujo de Trabajo

1. **Preparación de datos**: Se prepara un conjunto de correos etiquetados como spam o ham
2. **Entrenamiento**: El algoritmo analiza los correos y aprende las características de cada clase
3. **Evaluación**: Se prueba el modelo en un conjunto de datos no visto durante el entrenamiento
4. **Despliegue**: El modelo entrenado se usa para clasificar nuevos correos en tiempo real

### Ventajas del Enfoque

- **Eficiencia**: Clasificación rápida una vez entrenado
- **Interpretabilidad**: Las probabilidades proporcionan confianza en las predicciones
- **Adaptabilidad**: Puede reentrenarse con nuevos datos
- **Robustez**: Funciona bien incluso con la suposición de independencia

### Limitaciones y Mejoras Futuras

- **Suposición de independencia**: Las palabras en un texto real tienen dependencias contextuales
- **Vocabulario limitado**: Palabras no vistas en entrenamiento pueden afectar la precisión
- **Contexto**: No captura el orden de las palabras ni el contexto semántico

**Posibles mejoras**:
- Uso de n-gramas (secuencias de palabras) en lugar de palabras individuales
- Incorporación de características adicionales (remitente, asunto, headers)
- Modelos más avanzados como Support Vector Machines (SVM) o Redes Neuronales
- Análisis de sentimiento y detección de patrones más complejos

## Instalación y Uso

### Requisitos

- Python 3.7 o superior
- No se requieren dependencias externas (usa solo la biblioteca estándar)

### Instalación

1. Clonar o descargar el proyecto
2. (Opcional) Crear un entorno virtual:
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

### Uso

#### 🖥️ Interfaz Gráfica (Recomendado):

La forma más fácil de usar el filtro de spam es a través de la interfaz gráfica:

```bash
python gui.py
```

La interfaz gráfica incluye:
- **Pestaña "Clasificar Correo"**: Ingresa el texto de un correo y obtén la clasificación instantánea
- **Pestaña "Entrenar Modelo"**: Entrena el clasificador con un solo clic y ve los resultados
- **Pestaña "Estadísticas"**: Visualiza estadísticas detalladas del modelo entrenado

#### 📝 Uso desde Línea de Comandos:

##### Entrenar el modelo:

```bash
python train.py
```

Este comando:
- Carga los datos de entrenamiento
- Entrena el clasificador
- Evalúa el rendimiento
- Guarda el modelo en `spam_filter_model.json`

##### Clasificar un correo:

```bash
python predict.py "Texto del correo a clasificar"
```

O usar el script de forma interactiva:
```bash
python predict.py
```

### Ejemplo de Uso en Código

```python
from spam_filter import SpamFilter

# Crear y entrenar el clasificador
classifier = SpamFilter()
emails = [
    ("Ganaste un premio!", "spam"),
    ("Reunión mañana a las 10", "ham"),
    # ... más correos etiquetados
]
classifier.train(emails)

# Clasificar un nuevo correo
prediction, probability = classifier.predict("Oferta especial limitada!")
print(f"Predicción: {prediction}, Probabilidad: {probability}")
```

## Estructura del Proyecto

```
ia_cristian/
├── spam_filter.py      # Clasificador principal
├── data_loader.py      # Carga y preparación de datos
├── evaluation.py       # Métricas de evaluación
├── train.py           # Script de entrenamiento (línea de comandos)
├── predict.py         # Script de predicción (línea de comandos)
├── gui.py             # Interfaz gráfica de usuario (tkinter)
├── requirements.txt    # Dependencias (vacío, usa stdlib)
└── README.md          # Este archivo
```

## Resultados Esperados

Con el conjunto de datos de ejemplo proporcionado, el modelo debería alcanzar:
- **Accuracy**: > 85%
- **Precision**: > 80%
- **Recall**: > 80%
- **F1-Score**: > 80%

*Nota: Los resultados reales dependen de la calidad y cantidad de los datos de entrenamiento.*

## Bibliografía

Russell, S., & Norvig, P. (2020). **Artificial Intelligence: A Modern Approach** (4th ed., Global Edition). Pearson.

**Referencias específicas**:
- Capítulo 12: "Quantifying Uncertainty" - Fundamentos probabilísticos
- Capítulo 20: "Learning Probabilistic Models" - Modelos probabilísticos y Naive Bayes
- Capítulo 21: "Deep Learning" - Aprendizaje automático (contexto general)
- Sección 20.2.2: "Naive Bayes Models" - Implementación específica del clasificador Naive Bayes

El algoritmo implementado sigue los principios y la metodología descritos en estas secciones del libro, adaptados específicamente para el problema de clasificación de spam.

## Autor
Christian Jesús Pérez López
Proyecto desarrollado como práctica de aprendizaje supervisado en inteligencia artificial.

## Licencia

Este proyecto es de código abierto y está disponible para fines educativos.
