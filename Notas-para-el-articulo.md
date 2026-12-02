# Notas para el artículo: modelo final

Trabajo del 1 de diciembre de 2026, de noche, hasta pasada la medianoche. Sirve para redactar materiales y métodos, discusión y conclusiones. Los números de esta nota salen de los archivos guardados. No hay que volver a entrenar ni volver a abrir la prueba.

El borrador LaTeX está en la carpeta `Proyecto ML`, archivo `articulo.tex`, fuera de este repositorio. El título, el resumen y las palabras clave están en inglés. La introducción está escrita. Materiales y métodos, discusión y conclusiones siguen en esqueleto.

El código y los resultados están en el repositorio `plague-identification-model`, rama `main`:

https://github.com/pauqiu/plague-identification-model

Commits de esta sesión: `ee1c0f3` (entrenamientos, Grad-CAM y prueba) y `9a75a7f` (cuadernos con las salidas visibles).

## Qué pidió el profesor y qué plan seguimos

Sobre el avance de MobileNet, el profesor pidió lenguaje más formal y nombrar el método. El avance no dijo que fue aprendizaje por transferencia. También pidió usar Grad-CAM para ver si el modelo atiende a las lesiones. Para el modelo final, sugirió evaluar otra red y entrenar capas intermedias.

El plan, en este orden, fue:

1. Entrenar el mismo MobileNetV2 del avance, con la misma receta de dos fases que ya tenía EfficientNet-B3, y la preparación oficial de 224. Así se separa «entrenar las capas intermedias» de «cambiar de red».
2. Elegir el modelo final solo con validación. Gana el de mayor macro-F1, siempre que las plagas marcadas como sanas no empeoren.
3. Grad-CAM del modelo final, en fotos de validación, comparado con el MobileNet de capa final fija.
4. Abrir la prueba una sola vez, para los tres modelos de la tabla, sin reentrenar. Esos son los números del artículo.
5. Escribir el artículo IEEE. El póster se arma después, con el resultado de prueba ya escrito.

No se entrenó una tercera arquitectura. El póster es el viernes 4 de diciembre y EfficientNet-B3 ya era la otra red. El relleno blanco del preprocesamiento escrito no se usó en ningún modelo: los tres vieron la preparación oficial de sus pesos, con recorte central y normalización de ImageNet.

## Qué ya estaba hecho antes de hoy

Hace falta para leer la comparación. No se repitió en esta sesión.

| Qué | Dónde |
|---|---|
| MobileNetV2, solo capa final, extractor congelado | `notebooks/entrenamiento_mobilenet_v2.ipynb` y `models/mobilenet_v2_head/` |
| EfficientNet-B3, dos fases y luego ajuste fino | `notebooks/entrenamiento_efficientnet_b3.ipynb` y `models/efficientnet_b3_finetune/` |
| Reparto, semilla 42, 4403 / 942 / 942 | `reports/split.csv` |

Validación, antes de abrir la prueba:

| Modelo | Exactitud | Macro-F1 | Plaga marcada como sana | Té |
|---|---|---|---|---|
| MobileNetV2, capa final fija | 890 de 942 | 0,935 | 10 de 578 | 449 de 492 |
| EfficientNet-B3 afinada | 915 de 942 | 0,965 | 5 de 578 | 465 de 492 |

Esos números de validación sirvieron para elegir. No son el resultado oficial.

## 1. MobileNetV2 afinada

Se entrenó el mismo MobileNetV2, con pesos ImageNet (`MobileNet_V2_Weights.IMAGENET1K_V2`) y la preparación oficial: la imagen se lleva a 232 y se recorta el centro a 224. Semilla 42, lote 16, entropía cruzada, Adam. Dos épocas solo con la capa nueva, tasa 0,001. Ocho épocas afinando toda la red: filtros a 0,00001 y capa final a 0,0001. En la primera fase el extractor queda en modo de evaluación, para que la normalización por lotes no se mueva. En la segunda, toda la red entrena. Se conservó la época de mayor macro-F1 de validación. Fue la época 10, la última, con macro-F1 0,961.

Cada época tardó unos 35 segundos en la RTX 5080. Los pesos del MobileNet de capa final fija no se tocaron.

Archivos:

- Cuaderno: `notebooks/entrenamiento_mobilenet_v2_finetune.ipynb`. Ya tiene las salidas guardadas: registro de épocas, tablas y figuras. Volver a ejecutar la celda de entrenamiento reemplaza los pesos.
- Pesos, historial y figuras de validación: `models/mobilenet_v2_finetune/`.

Validación de esta corrida: 911 de 942, macro-F1 0,961, 6 de 578 plagas marcadas como sanas, té 462 de 492. Afinar el MobileNet cerró casi toda la distancia con EfficientNet en validación. No lo superó. El recall de green mirid bajó a 165 de 189 y el de helopeltis subió a 86 de 89: el mismo cruce que ya se veía en EfficientNet.

## 2. Decisión del modelo final

Regla, aplicada solo con validación: mayor macro-F1, y las plagas marcadas como sanas no pueden empeorar.

| Modelo | Exactitud | Macro-F1 | Plaga marcada como sana |
|---|---|---|---|
| MobileNetV2, capa final fija | 890 de 942 (0,945) | 0,935 | 10 de 578 |
| MobileNetV2 afinada | 911 de 942 (0,967) | 0,961 | 6 de 578 |
| EfficientNet-B3 afinada | 915 de 942 (0,971) | 0,965 | 5 de 578 |

El modelo final es EfficientNet-B3 afinada. El MobileNet afinado queda como control: entrenar las capas intermedias mejora, y cambiar de red todavía suma un poco. Esa comparación mezcla arquitectura, tamaño de entrada (224 frente a 300) y ajuste fino. En el artículo hay que decirlo así. El par de MobileNets, en cambio, usa la misma red y la misma entrada: ahí el cambio es el ajuste fino.

Antes de mirar la prueba se volvió a correr la validación de los tres modelos. Coincidió con estos conteos. Si no hubiera coincidido, la prueba no se calculaba.

## 3. Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) muestra qué zonas de la foto empujan la clase predicha. El mapa sale de la última salida del extractor: 10 por 10 en EfficientNet-B3 y 7 por 7 en MobileNetV2. Se estira hasta el recorte que vio cada red. Es grueso. No recorta la lesión píxel a píxel.

Se calculó sobre el modelo final y, en las mismas fotos, sobre el MobileNet de capa final fija. Solo validación. No se reentrenó. Cada mapa corresponde a la clase que ese modelo predijo.

Archivos:

- Cuaderno, con la lámina ya visible: `notebooks/gradcam_validacion.ipynb`
- Lámina: `models/efficientnet_b3_finetune/gradcam/gradcam_comparacion.png`
- Lista de las seis fotos: `models/efficientnet_b3_finetune/gradcam/ejemplos.json`
- Otras fotos revisadas, por si se quiere mirar el resto: `models/efficientnet_b3_finetune/gradcam/candidates/`

Las seis filas no son una muestra al azar. Se eligieron porque en la foto se ve la mancha, el borde dañado o una lámina limpia.

| Fila | Foto | EfficientNet-B3 | MobileNet, capa final | Qué se vio |
|---|---|---|---|---|
| Agalla de mango, ambos aciertan | `mango gall midge (12).jpg` | agalla del mango | agalla del mango | Los dos se concentran en los bultos del borde. EfficientNet queda más ceñido. |
| Green mirid, ambos aciertan | `green_mirid_bug_00648.jpg` | green mirid | green mirid | Los dos se quedan en la mitad manchada, no en el papel. |
| Green mirid que EfficientNet llama sana | `green_mirid_bug_00972.jpg` | sana | green mirid | Hay dos manchas claras. EfficientNet las deja frías y mira la lámina limpia. MobileNet pone el pico sobre las manchas y acierta. |
| Green mirid que ambos llaman helopeltis | `green_mirid_bug_00694.jpg` | helopeltis | helopeltis | Los dos miran el tejido oscuro. Confunden dos lesiones. |
| Green mirid que ambos llaman sana | `green_mirid_bug_00439.jpg` | sana | sana | El mapa de MobileNet se va al papel alrededor de la hoja. |
| Hoja sana de té, ambos aciertan | `healthy_00009.jpg` | sana | sana | Los dos miran la lámina, no el fondo. |

Qué se puede afirmar, y qué no. Cuando el daño es evidente, el modelo final usa la lesión. Cuando la marca es poca, puede ignorarla y llamar la hoja sana. El cruce green mirid con helopeltis ocurre mirando el tejido dañado, no el fondo. El fondo no desapareció del todo: en `green_mirid_bug_00439` el mapa de MobileNet cae sobre el papel. Esto vale para esas seis fotos. No es una métrica y no cambia el modelo.

## 4. La prueba, una sola vez

Se abrió el conjunto de prueba para los tres modelos ya congelados. No se reentrenó después. El script se niega a calcularla otra vez si el archivo de resultados ya existe.

Archivos:

- Cuaderno que solo lee lo guardado, con tablas y matrices visibles: `notebooks/evaluacion_prueba.ipynb`
- Script de la pasada única: `evaluacion_prueba.py`
- Números: `models/test_evaluation/test_results.json`
- Predicción de cada foto: `models/test_evaluation/predictions.csv`
- Matrices: `models/test_evaluation/confusion_efficientnet_b3.png`, `confusion_mobilenet_v2_finetune.png`, `confusion_mobilenet_v2_head.png`

Definiciones, para no mezclarlas en el texto:

- Exactitud: fotos bien clasificadas sobre 942.
- Macro-F1: la medida F1 de cada clase, promediada. Una clase chica pesa igual que una grande.
- Sensibilidad, en el corte plaga frente a sana: hojas con plaga que no fueron llamadas sanas. Confundir dos plagas cuenta como plaga detectada.
- Especificidad: hojas sanas que siguieron como sanas.
- Plaga marcada como sana: el complemento de esa sensibilidad. Es el error que la propuesta quería bajo el 15 %.

Resultado oficial, conjunto de prueba:

| Modelo | Exactitud | Macro-F1 | Plaga marcada como sana | Sensibilidad | Especificidad | Té |
|---|---|---|---|---|---|---|
| EfficientNet-B3 afinada | 924 de 942 (0,981) | 0,977 | 5 de 578 | 573 de 578 | 364 de 364 | 463 de 480 |
| MobileNetV2 afinada | 902 de 942 (0,958) | 0,948 | 6 de 578 | 572 de 578 | 361 de 364 | 442 de 480 |
| MobileNetV2, capa final fija | 890 de 942 (0,945) | 0,937 | 12 de 578 | 566 de 578 | 351 de 364 | 440 de 480 |

Los dos criterios de la propuesta se cumplen de sobra en el modelo final: exactitud muy por encima del 80 %, y 5 de 578 es cerca de un 0,9 %, frente al límite del 15 %.

EfficientNet-B3 en la prueba, por clase. La sensibilidad de la clase es los aciertos sobre el soporte.

| Clase | Aciertos | Sensibilidad |
|---|---|---|
| Agalla del mango | 74 de 74 | 1 |
| Ácaros rojos del tomate | 149 de 150 | 0,993 |
| Green mirid | 179 de 189 | 0,947 |
| Helopeltis | 83 de 89 | 0,933 |
| Ácaros rojos del té | 75 de 76 | 0,987 |
| Sana | 364 de 364 | 1 |

Por colección, el mismo modelo: Multi-Crop 162 de 162, PlantVillage 299 de 300, teaLeafBD 463 de 480.

Las 18 fotos mal clasificadas se reparten así. No hay errores de mango ni de hojas sanas. La única falla fuera del té es un tomate llamado sano: es el 299 de 300 de PlantVillage. Las otras 17 son de té.

De las cinco plagas marcadas como sanas, cuatro son de té y una es de tomate: dos green mirid, un helopeltis, un ácaro del té y un ácaro del tomate. Las otras 13 son cruces entre plagas de té. El grueso es green mirid con helopeltis: 7 green mirid llamadas helopeltis y 5 al revés. Además, un green mirid fue llamado ácaro del té.

En el té de la prueba hay 480 fotos y 354 con plaga. EfficientNet acertó 463 de 480 y marcó como sanas 4 de esas 354 plagas.

La prueba confirma la elección hecha en validación. EfficientNet sigue primero. El MobileNet afinado sigue por encima del de capa final fija, y por debajo de EfficientNet. En validación el MobileNet afinado estaba más cerca (911 frente a 915). En la prueba la distancia es mayor (902 frente a 924).

## Cómo está el borrador del artículo

`articulo.tex` ya tiene:

- Título, resumen y palabras clave en inglés. El resumen se acortó: problema, riesgo de reconocer la colección, tres protocolos, resultado de prueba y Grad-CAM. Los nombres de las cinco plagas y el detalle del té están en la introducción, no en el resumen.
- Introducción en español, en cuatro párrafos: la foto y las dos preguntas, las seis clases y por qué la colección puede bastar para acertar, el aprendizaje por transferencia y los tres protocolos, y el mapa del artículo con el resultado de prueba.
- Esqueleto de materiales y métodos, discusión y conclusiones.
- Reproducibilidad, con la URL del repositorio.
- Cuatro referencias: ImageNet, MobileNetV2, EfficientNet y Grad-CAM.

Falta escribir de verdad materiales y métodos, la discusión y las conclusiones. Los correos y el orden de los autores están anotados como comentarios. No salen impresos.

Para el texto formal, la primera vez hay que escribir el término completo: aprendizaje por transferencia, red neuronal convolucional, ajuste fino, entropía cruzada, Gradient-weighted Class Activation Mapping (Grad-CAM). En un problema de este tipo, las medidas de cabecera son sensibilidad y especificidad, junto con la exactitud, la macro-F1 y la matriz. La exactitud y la macro-F1 no se sustituyen: las clases no tienen el mismo tamaño.

## Qué no conviene afirmar

- Que la prueba se usó para elegir el modelo. Se eligió con validación y luego se abrió una vez.
- Que el relleno blanco forma parte de lo que vieron las redes.
- Que Grad-CAM demuestra el resultado numérico. Ilustra seis fotos.
- Que EfficientNet es mejor solo por ser EfficientNet. También cambian el tamaño de entrada y el hecho de afinar. El control limpio del ajuste fino es el par de MobileNets.
- Que ya no hay atajo de fondo. En una de las seis fotos el mapa de MobileNet cae sobre el papel.
- Hardware que no medimos. Lo que consta es la RTX 5080 y los tiempos de las épocas de MobileNet afinado, unos 35 segundos. Los tiempos de las otras dos corridas están en sus `training_history.json`.
