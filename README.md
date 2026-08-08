# WorkShop 2
# Experiment: Real-Time Object Detection Using YOLOv4 

## Developed by: Deepak K R
## Reg No: 212225040057

### Aim

To perform real-time object detection using a pre-trained YOLOv4 model through the laptop camera and display the detected objects with bounding boxes, class labels, and confidence scores.

### Theory

YOLO (You Only Look Once) is a deep-learning-based object detection algorithm that detects objects in an image or video frame in a single pass. YOLOv4 provides a good balance between detection speed and accuracy, making it suitable for real-time applications.

In this experiment, the laptop camera captures video frames continuously. Each frame is converted into a suitable input format and given to the YOLOv4 neural network. The model identifies objects, predicts their locations using bounding boxes, and assigns class labels and confidence scores. Non-Maximum Suppression (NMS) is used to eliminate overlapping bounding boxes corresponding to the same object.

### Algorithm

1. Start the program.
2. Import the required libraries such as OpenCV and NumPy.
3. Load the YOLOv4 configuration file, trained weights, and COCO class names.
4. Load the YOLOv4 network using OpenCV's DNN module.
5. Initialize the laptop camera using `VideoCapture()`.
6. Capture a video frame from the camera.
7. Convert the frame into a blob and resize it to the required input size.
8. Pass the blob through the YOLOv4 network.
9. Obtain the detected objects, confidence scores, and bounding-box coordinates.
10. Filter detections based on the confidence threshold.
11. Apply Non-Maximum Suppression to remove duplicate or overlapping detections.
12. Draw bounding boxes and display the class name and confidence score.
13. Display the processed frame inside the Jupyter Notebook.
14. Continue processing frames until the execution is interrupted.
15. Release the camera and terminate the program.

### Program: 

```python
import cv2
import numpy as np
from IPython.display import display, Image, clear_output

net = cv2.dnn.readNet("yolov4.weights", "yolov4.cfg")

with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    height, width = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(
        frame,
        1 / 255.0,
        (416, 416),
        swapRB=True,
        crop=False
    )

    net.setInput(blob)
    outputs = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if confidence > 0.5:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indexes = cv2.dnn.NMSBoxes(
        boxes,
        confidences,
        0.5,
        0.4
    )

    for i in indexes:
        i = int(i)

        x, y, w, h = boxes[i]
        label = classes[class_ids[i]]
        confidence = confidences[i]

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"{label}: {confidence:.2f}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    _, buffer = cv2.imencode(".jpg", frame)

    clear_output(wait=True)
    display(Image(data=buffer.tobytes()))

cap.release()
```

### Output:

![img](<Screenshot 2026-08-08 215821.png>)

### Result
Thus, real-time object detection was successfully performed using the YOLOv4 model and laptop camera. The detected objects were displayed with their corresponding bounding boxes, class labels, and confidence scores inside the Jupyter Notebook.
