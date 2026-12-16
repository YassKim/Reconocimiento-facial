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






# Procesar todos los rostros detectados
process_faces = lambda faces, frame: list(map(lambda face: process_face(face, frame), faces))


# Procesar un cuadro de video
process_frame = lambda cap, face_cascade: (
    lambda ret, frame: (
        lambda faces: (
            process_faces(faces, frame),
            cv2.imshow('Reconocimiento Facial', frame),
            ret
        )
    )(face_cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.3, 5)) if ret else None
)(*cap.read())


# Flujo recursivo de video
process_video = lambda cap, face_cascade: (
    process_video(cap, face_cascade) if process_frame(cap, face_cascade) and cv2.waitKey(1) & 0xFF != 27 else None
)


# Función principal
main = lambda: (
    lambda cap, face_cascade: (
        process_video(cap, face_cascade),
        cap.release(),
        cv2.destroyAllWindows()
    )
)(cv2.VideoCapture(0, cv2.CAP_DSHOW), cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'))


# Ejecutar el programa
if __name__ == '__main__':
    main()



