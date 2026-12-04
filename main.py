import cv2
from dotenv import load_dotenv
import os

from inference_sdk import InferenceHTTPClient

load_dotenv()
client = InferenceHTTPClient.init(
    api_url="https://serverless.roboflow.com",
    api_key=os.getenv('API_KEY')
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('Cannot open camera')
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print('Кадр Жок')
        break


    results = client.infer(frame, model_id=os.getenv("MODEL_ID"))
    for i in results.get('predictions', []):
        x = i['x']
        y = i['y']
        width = i['width']
        height = i['height']
        confidence = i['confidence']
        class_name = i['class']

        x1 = int(x - (width / 2))
        y1 = int(y - (height / 2))
        x2 = int(x + (width / 2))
        y2 = int(y + (height / 2))


        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, f'{class_name}, {round(confidence, 2)*100}%', (x1, y1-20),
                    cv2.FONT_ITALIC, 0.8, (255, 0, 255), 2)


    frame = cv2.resize(frame, (640, 480))
    cv2.imshow('Animals detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
















