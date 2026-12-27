# NeuroCheck EEG: buscar demencia en las ondas del cerebro

Un electroencefalograma mide la actividad del cerebro con electrodos sobre la cabeza, sin dolor y en pocos minutos. Este proyecto prueba cuánto dice sobre una demencia, con grabaciones públicas de **88 personas**: 36 con alzhéimer, 23 con demencia frontotemporal y 29 sanas.

Con la señal de alguien que el modelo nunca vio, acierta si tiene alzhéimer o está sano en **50 de 65 personas (77 %)**. Entre los dos tipos de demencia no logra distinguir.

![Cuánta señal hay en cada frecuencia en los tres grupos](figuras/espectros.png)

Con los ojos cerrados, una persona sana produce un ritmo de unas diez ondas por segundo, el **alfa**: es la subida de la línea azul. En las personas con demencia casi no se ve. La línea es la persona del medio de cada grupo, y la franja, la mitad central.

No es una herramienta médica ni sirve para diagnosticar.

## A cuántas personas acierta

![Lo que dijo el modelo de cada persona, y la curva ROC](figuras/personas.png)

Cada punto es una persona. Para predecir a cada una se entrena con todas las demás.

| Pregunta | Aciertos | Promedio por grupo | Decir siempre lo mismo |
| --- | --- | --- | --- |
| Alzhéimer o sano | 50 de 65 | 77 % | 50 % |
| Frontotemporal o sano | 43 de 52 | 83 % | 50 % |
| Con demencia o sano | 72 de 88 | 81 % | 50 % |
| Alzhéimer o frontotemporal | 32 de 59 | 52 % | 50 % |
| Los tres grupos | 53 de 88 | 58 % | 33 % |

- El promedio por grupo cuenta igual a las personas sanas y a las enfermas, aunque no haya la misma cantidad.
- En alzhéimer o sano, el intervalo de confianza del 95 % va entre 65 % y 85 %. Son pocas personas.
- Con los diagnósticos desordenados al azar 500 veces, el mismo método acierta 49 % en promedio y 70 % como máximo.
- Solo con la edad y el sexo se llega a 64 %. La señal acierta más que eso.
- Dejando fuera a una de cada diez personas en vez de una sola, con veinte repartos distintos, el promedio es 79 %.

## Qué cambia y dónde

![Diferencia de cada banda sobre la cabeza](figuras/cabezas.png)

La cabeza se ve desde arriba, con la nariz hacia arriba. En las personas con alzhéimer, el alfa de la parte de atrás baja 47 % frente a las sanas, y el theta, que es más lento, sube 12 %. En la demencia frontotemporal el alfa baja casi lo mismo, 41 %, y eso ayuda a entender por qué cuesta distinguirlas.

| Banda sola | Ondas por segundo | Aciertos de 65 | Promedio por grupo |
| --- | --- | --- | --- |
| Delta | 0,5 a 4 | 49 | 74 % |
| Theta | 4 a 8 | 46 | 72 % |
| Alfa | 8 a 12 | 50 | 76 % |
| Beta | 12 a 30 | 50 | 77 % |
| Gamma | 30 a 45 | 37 | 57 % |

Con solo los primeros 30 segundos de grabación, el promedio por grupo es 75 %.

## Otros modelos

La misma pregunta, alzhéimer o sano, y las mismas 65 personas.

| Modelo | Aciertos | Promedio por grupo | Área bajo la curva |
| --- | --- | --- | --- |
| ShallowConvNet | 54 de 65 | 84 % | 0,92 |
| EEGNet | 54 de 65 | 84 % | 0,88 |
| SVM lineal | 53 de 65 | 81 % | 0,90 |
| Red neuronal | 51 de 65 | 78 % | 0,85 |
| LDA | 50 de 65 | 77 % | 0,85 |
| SVM con núcleo RBF | 50 de 65 | 77 % | 0,84 |
| Vecinos más cercanos | 49 de 65 | 76 % | 0,81 |
| Extra Trees | 48 de 65 | 73 % | 0,86 |
| Árboles con refuerzo | 48 de 65 | 74 % | 0,83 |
| Bosque aleatorio | 47 de 65 | 72 % | 0,84 |
| AdaBoost | 46 de 65 | 70 % | 0,82 |

El modelo del proyecto es LDA, elegido antes de medir. Con 65 personas, las diferencias entre los primeros caben en la casualidad.

Las dos redes neuronales miran la señal misma en trozos de dos segundos, y su respuesta es el promedio de todos los trozos de la persona. Todos los trozos de alguien quedan del mismo lado: o se aprende con esa persona, o se prueba con ella. La tabla junta tres repartos de las personas; con uno solo, EEGNet va de 65 % a 87 % y ShallowConvNet de 80 % a 87 %.

## Límites

- Son 88 personas de un solo hospital, grabadas con un mismo equipo. No dice cuánto acertaría en otro lugar.
- Todas tenían ya su diagnóstico. No se probó con personas que recién empiezan a tener síntomas, que es donde más haría falta.
- Lo que dice el modelo no acompaña a la gravedad: entre las personas con alzhéimer, no se relaciona con su examen cognitivo.
- El alfa también baja con el sueño, los medicamentos y otras enfermedades.

## Usarlo

Hace falta Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ondas                    # Mide y dibuja; tarda unos minutos
```

Eso usa [`conjunto/espectros.npz`](conjunto/espectros.npz), el resumen de las 88 grabaciones. Para empezar desde las grabaciones:

```bash
python -m ondas descargar          # 3 GB, desde OpenNeuro
python -m ondas preparar           # Vuelve a hacer el resumen
pip install -r requirements-redes.txt
python -m ondas redes              # Las redes neuronales; conviene una tarjeta gráfica
```

| Carpeta | Contenido |
| --- | --- |
| [`analisis.ipynb`](analisis.ipynb) | El recorrido paso a paso, ya ejecutado |
| [`ondas/`](ondas) | Lectura, espectros, modelos, redes y figuras |
| [`conjunto/`](conjunto) | Las personas, el resumen de sus grabaciones y la descripción original |
| [`resultados/`](resultados) | Todas las cifras de esta página |
| [`pruebas/`](pruebas) | Pruebas con personas inventadas: encuentra el efecto que hay y no encuentra nada donde no hay |
| [`version-original/`](version-original) | El cuaderno de la hackathon |

Para las pruebas: `pip install -r requirements-pruebas.txt` y `pytest`.

## Créditos

- Grabaciones: Miltiadous et al. (2023), *A Dataset of Scalp EEG Recordings of Alzheimer's Disease, Frontotemporal Dementia and Healthy Subjects from Routine EEG*, Data 8(6), 95, [doi:10.3390/data8060095](https://doi.org/10.3390/data8060095). Publicadas en [OpenNeuro ds004504](https://openneuro.org/datasets/ds004504/versions/1.0.7) con licencia CC0. Se usan las que los autores ya limpiaron de parpadeos y movimientos.
- Empezó en mayo de 2025 como la parte de señales de [NeuroCheck](https://github.com/cesarveraa/neurocheck-compassionate-care).
- Letra de las figuras: Lato, de Łukasz Dziedzic, con [licencia OFL](fuentes/OFL.txt).

## Contacto

Cesar Vera: [LinkedIn](https://www.linkedin.com/in/cesar-mateo-vera) o [cesar.vera.andrade@gmail.com](mailto:cesar.vera.andrade@gmail.com).
