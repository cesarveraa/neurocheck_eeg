# NeuroCheck EEG

Experimentos para distinguir, a partir de un electroencefalograma (EEG), entre personas con alzhéimer, con demencia frontotemporal y sanas. Es la parte de señales de [NeuroCheck](https://github.com/cesarveraa/neurocheck-compassionate-care).

## Estado

Experimento de mayo de 2025, **terminado y sin uso clínico**. NeuroCheck se preparó para una hackathon en la que al final el equipo no participó.

## Datos

Usa el conjunto público [OpenNeuro ds004504](https://openneuro.org/datasets/ds004504/versions/1.0.7) (licencia CC0): 88 personas, 36 con alzhéimer, 23 con demencia frontotemporal y 29 sanas. Este repositorio guarda las variables calculadas, no las señales originales.

> Miltiadous et al. (2023). *A Dataset of Scalp EEG Recordings of Alzheimer's Disease, Frontotemporal Dementia and Healthy Subjects from Routine EEG*. Data, 8(6), 95. [doi:10.3390/data8060095](https://doi.org/10.3390/data8060095)

## Contenido

| Archivo | Qué es |
| --- | --- |
| `EGG_procesamiento.ipynb` | Lectura de señales, cálculo de variables y entrenamiento |
| `eeg_*.csv` | Potencia de las bandas delta, theta, alfa y beta por fragmento |
| `best_configurations.csv` | Búsqueda del tamaño de fragmento y del filtro |
| `best_*.pt` | Pesos de las redes neuronales |
| `participants.tsv`, `dataset_description.json` | Descripción del conjunto original |

## Ejecutar el cuaderno

Hay que descargar antes el conjunto de OpenNeuro. Usa MNE, scikit-learn, XGBoost y PyTorch.

## Contacto

[LinkedIn](https://www.linkedin.com/in/cesar-mateo-vera) · cesar.vera.andrade@gmail.com
