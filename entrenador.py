from keras_facenet import FaceNet
import numpy as np
import os
import cv2


embedder = FaceNet()


# Función para procesar un solo archivo
process_file = lambda file, person_path, label: (
    embedder.embeddings([cv2.cvtColor(cv2.imread(os.path.join(person_path, file)), cv2.COLOR_BGR2RGB)])[0],
    label
)


# Función para procesar los archivos de una persona
process_person_files = lambda files, person_path, label: (
    list(map(lambda file: process_file(file, person_path, label)[0], files)),
    list(map(lambda _: label, files))
)


# Función para procesar una persona
process_person = lambda person_label, data_path: (
    process_person_files(
        os.listdir(os.path.join(data_path, person_label[1])),
        os.path.join(data_path, person_label[1]),
        person_label[0]
    )
)


# Función principal usando map
def load_and_compute_embeddings_map(data_path):
    people_list = os.listdir(data_path)


    # Aplicar map para cada persona
    results = list(
        map(
            lambda person_label: process_person(person_label, data_path),
            enumerate(people_list)
        )
    )


    # Concatenar los embeddings y etiquetas
    return (
        np.concatenate(list(map(lambda result: result[0], results))),
        np.concatenate(list(map(lambda result: result[1], results))),
        people_list
    )


data_path = 'C:/Users/Home/Desktop/reconocimiento facial/Data' # Cambiar directorio de la carpeta
embeddings, labels, people_list = load_and_compute_embeddings_map(data_path)


np.save('embeddings.npy', embeddings)
np.save('labels.npy', labels)
np.save('people_list.npy', people_list)


