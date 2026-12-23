# Clasificador de imágenes con redes neuronales convolucionales

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)

Clasificador de imágenes que distingue entre dos Pokémon (**Pikachu** y **Rattata**) con una CNN pequeña. Es un ejercicio de visión por computadora de principio a fin: carga y preprocesamiento de imágenes, entrenamiento, evaluación y predicción sobre imágenes nuevas.

## Cómo funciona

1. **Datos:** carpeta `PokemonData/` con imágenes por clase (62 de Pikachu y 43 de Rattata).
2. **Preprocesamiento:** redimensionado a 150×150, escala de grises y normalización. División 90 % entrenamiento y 10 % prueba.
3. **Modelo:** CNN con cuatro bloques `Conv2D + MaxPooling` (10, 20, 30 y 40 filtros) y salida `softmax`. Unos 22 000 parámetros.
4. **Entrenamiento:** Adam, hasta 30 épocas, con parada anticipada y registro en TensorBoard. El modelo se guarda en `mymodel/finalModel.h5`.
5. **Predicción propia:** coloca imágenes en `predecir/` y el notebook muestra la clase estimada y su confianza.

## Resultados

![Imágenes nuevas clasificadas por el modelo](docs/predicciones.png)

| Precisión | Pérdida |
|---|---|
| ![Precisión](docs/accuracy.png) | ![Pérdida](docs/loss.png) |

Precisión de prueba de **90,9 %**. El conjunto de prueba tiene solo 11 imágenes, así que el resultado es ilustrativo y no concluyente.

## Siguientes mejoras

- Más datos y aumento de datos.
- Validación cruzada y matriz de confusión.
- Transfer learning (por ejemplo MobileNet) para clasificar más clases.

## Ejecutar

```bash
pip install -r requirements.txt
jupyter notebook pokemonClassifier.ipynb
```
