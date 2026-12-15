from keras_facenet import FaceNet
import numpy as np
import cv2


# Reconocer un rostro
recognize_face = lambda face_img: (
    lambda embeddings, labels, people_list: (
        lambda face_embedding: (
            lambda distances: (
                lambda min_distance_index: (
                    (people_list[labels[min_distance_index]], distances[min_distance_index])
                    if distances[min_distance_index] < 0.6 else ("Desconocido", None)
                )
            )(np.argmin(distances))
        )(np.linalg.norm(embeddings - face_embedding, axis=1))
    )(FaceNet().embeddings([face_img])[0])
)(
    np.load('embeddings.npy'),
    np.load('labels.npy'),
    np.load('people_list.npy')
)


# Procesar un rostro individual y clasificarlo como desconocido
process_face = lambda face, frame: (
    lambda face_img: (
        lambda face_name, _: (
            cv2.rectangle(frame, (face[0], face[1]), (face[0] + face[2], face[1] + face[3]),
                          (0, 255, 0) if face_name != "Desconocido" else (0, 0, 255), 2),
            cv2.putText(frame, face_name, (face[0], face[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0) if face_name != "Desconocido" else (0, 0, 255), 2)
        )
    )(*recognize_face(cv2.cvtColor(frame[face[1]:face[1]+face[3], face[0]:face[0]+face[2]], cv2.COLOR_BGR2RGB)))
)(face)