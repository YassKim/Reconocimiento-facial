import cv2
import os
import imutils


# Función para crear el directorio de la persona si no existe
def crear_directorio(personName, dataPath):
    return os.makedirs(f'{dataPath}/{personName}', exist_ok=True), f'{dataPath}/{personName}'


# Función para detectar rostros en un frame
def detectar_rostros(frame, faceClassif):
    return faceClassif.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.3, 5)


# Función para guardar el rostro
def guardar_rostro(rostro, personPath, count):
    return cv2.imwrite(f'{personPath}/rostro_{count}.jpg', cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC))


# Función recursiva para procesar el video
def procesar_video(cap, faceClassif, personPath, count=0):
    # Leer un nuevo frame
    ret, frame = cap.read()
   
    # Si no hay más frames o ya se capturaron 200 imágenes, detener el proceso
    if not ret or count >= 200:
        cap.release()
        cv2.destroyAllWindows()
        return count


    # Guardar los rostros detectados
    list(map(
        lambda face: guardar_rostro(frame[face[1]:face[1]+face[3], face[0]:face[0]+face[2]], personPath, count),
        detectar_rostros(imutils.resize(frame, width=640), faceClassif)
    ))


    # Mostrar el frame y esperar por la tecla ESC
    cv2.imshow('frame', frame)
    cv2.waitKey(1)


    # Llamar recursivamente con el siguiente frame y actualizar el contador
    return procesar_video(cap, faceClassif, personPath, count + len(detectar_rostros(imutils.resize(frame, width=640), faceClassif)))


# Función principal para inicializar todo 
def iniciar_reconocimiento(personName):
    return (
        crear_directorio(personName, 'C:/Users/Home/Desktop/reconocimiento facial/Data')[0],  # Crear directorio si no existe
        procesar_video(cv2.VideoCapture(0, cv2.CAP_DSHOW), cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'),
                        crear_directorio(personName, 'C:/Users/Home/Desktop/reconocimiento facial/Data')[1])  # Procesar el video
    )


# Llamar a la función principal
iniciar_reconocimiento('Yass')
