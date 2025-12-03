import cv2
import os
from keras.models import load_model
import numpy as np
from pygame import mixer

mixer.init()
sound = mixer.Sound('alarm.wav')


face = cv2.CascadeClassifier(r'haar cascade files\haarcascade_frontalface_alt.xml')
leye = cv2.CascadeClassifier(r'haar cascade files\haarcascade_lefteye_2splits.xml')
reye = cv2.CascadeClassifier(r'haar cascade files\haarcascade_righteye_2splits.xml')

model = load_model('models/cnncat2.h5')

cap = cv2.VideoCapture(0)
font = cv2.FONT_HERSHEY_COMPLEX_SMALL
score = 0
thicc = 2
alarm_on = False  # Track alarm state

while True:
    ret, frame = cap.read()
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face.detectMultiScale(gray, minNeighbors=5, scaleFactor=1.1, minSize=(25, 25))
    left_eye = leye.detectMultiScale(gray)
    right_eye = reye.detectMultiScale(gray)

    cv2.rectangle(frame, (0, height - 50), (200, height), (0, 0, 0), thickness=cv2.FILLED)

    rpred, lpred = [1], [1]  # Default as open

    for (x, y, w, h) in right_eye:
        r_eye = cv2.resize(cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY), (24, 24))
        r_eye = np.expand_dims(r_eye / 255.0, axis=(0, -1))  # Normalize and reshape
        rpred = np.argmax(model.predict(r_eye), axis=1)
        break  # Process only the first detected eye

    for (x, y, w, h) in left_eye:
        l_eye = cv2.resize(cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY), (24, 24))
        l_eye = np.expand_dims(l_eye / 255.0, axis=(0, -1))  # Normalize and reshape
        lpred = np.argmax(model.predict(l_eye), axis=1)
        break  # Process only the first detected eye

    if rpred[0] == 0 and lpred[0] == 0:  # Both eyes closed
        score += 1
        cv2.putText(frame, "Closed", (10, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)
    else:  # At least one eye is open
        score = max(0, score - 1)  # Decrease score but keep it non-negative
        cv2.putText(frame, "Open", (10, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(frame, f'Score: {score}', (100, height - 20), font, 1, (255, 255, 255), 1, cv2.LINE_AA)

    if score > 6:
        if not alarm_on:
            sound.play(-1)  # Loop alarm
            alarm_on = True  # Set alarm state to ON
        cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 255), min(16, thicc + 2))
    elif alarm_on:
        sound.stop()  # Stop alarm when eyes reopen
        alarm_on = False  # Reset alarm state

    cv2.imshow('Drowsiness Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
