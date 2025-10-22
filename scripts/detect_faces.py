import numpy as np
import cv2

# Load the image
image = cv2.imread(r'opencv.jpg')  # Replace with your actual image file

# Check if the image loaded successfully
if image is None:
    print("Error: Image not found or unable to load.")
else:
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Load the face detection model (Haar Cascade)
    face_classifier = cv2.CascadeClassifier(r'haarcascade_frontalface_default.xml')

    # Detect faces
    faces = face_classifier.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    # If no faces found
    if len(faces) == 0:
        print('No face found')
    else:
        print(f'{len(faces)} face(s) detected')

        for (x, y, w, h) in faces:
            # Draw rectangle around each face
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Show the output image with rectangles
        cv2.imshow('Detected Faces', image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
