import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model("keras_model_fixed.h5", compile=False)


# Load labels
with open("labels.txt", "r") as f:
    labels = f.read().splitlines()

# Function to predict waste type
def predict_waste(img_path):
    img = cv2.imread(img_path)
    img_resized = cv2.resize(img, (224, 224))  # MobileNetV2 input
    img_array = np.expand_dims(img_resized, axis=0) / 255.0

    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    class_label = labels[class_index]
    confidence = float(np.max(prediction)) * 100

    print(f"Prediction: {class_label} ({confidence:.2f}%)")
    return class_label, confidence

# For real-time camera input
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img_array = cv2.resize(frame, (224, 224))
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    class_label = labels[class_index]
    confidence = float(np.max(prediction)) * 100

    # Display the result
    cv2.putText(frame, f"{class_label} ({confidence:.2f}%)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Waste Sorting AI", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
