from ultralytics import YOLO
import cv2
import numpy as np

model=YOLO("yolo11n.pt")

image_path="bus.jpg"
image=cv2.imread(image_path)

results=model(image)[0] 
num_class=len(results.names)
colors={
    i: tuple(np.random.randint(0,255,3).tolist())
    for i in range(num_class)
}

for box, conf, cls_id in zip(results.boxes.xyxy,results.boxes.conf,results.boxes.cls):
    x1,y1,x2,y2=map(int,box)
    class_id=int(cls_id)
    class_name=results.names[class_id]
    color=colors[class_id]

    cv2.rectangle(image,(x1,y1),(x2,y2),color,2)

    label= f"{class_name}{conf:2f}"
    cv2.putText(image,label,(x1,y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
    
cv2.imshow("YOLO Detection",image)
cv2.waitKey(0)
cv2.destrroyAllWindows()