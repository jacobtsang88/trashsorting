#based on edjeelectronics calorie counter code on his github.
#used to run the YOLO model.
import os
import sys
import cv2
from ultralytics import YOLO
import yaml

model_path = '../yolo26n.pt'  # Path to model
min_thresh = 0.50                      # Minimum detection threshold
cam_index = 0                          # Index of USB camera
imgW, imgH = 1280, 720                 # Resolution to run USB camera at
#record = False                         # dont record result video

#create dictionary from yaml or reference yaml in order to find the bins?
with open("../configs/bins.yaml") as f:
    bin_dictionary = yaml.safe_load(f)

#load model
model = YOLO(model_path, task='detect')
labels = model.names

#init camera
cap = cv2.videoCapture(cam_index)
#this just updates width and height, ret is just a throwaway boolean, doesnt rlly mean much
#used to check if cam works basically
ret = cap.set(3, imgW)
ret = cap.set(4, imgH)

# Set bounding box colors (using the Tableu 10 color scheme)
bbox_colors = [(164,120,87), (68,148,228), (93,97,209), (178,182,133), (88,159,106), 
              (96,202,231), (159,124,168), (169,162,241), (98,118,150), (172,176,184)]

#main inference loop!!
while True:

    #frame from counter
    ret, frame = cap.read()
    if (frame is None) or (not ret):
        print('Unable to read frames from the camera. This indicates the camera is disconnected or not working. Exiting program.')
        break

    #run inference on frame w tracking enabled (helps obj be consistently detected in each frame)
    results = model.track(frame, persist=True, verbose=False)

    #extract results
    detections = results[0].boxes

    #initialize var to hold everything detected
    trash_detected = []

    #go thru each detection to get bbox cords, conf, and class
    for i in range(len(detections)):

        #bbox coords get
        #ultralytics returns in tensor format, which converts to reg python array
        xyxy_tensor = detections[i].xyxy.cpu()
        xyxy = xyxy_tensor.numpy().squeeze() # Convert tensors to Numpy array
        xmin, ymin, xmax, ymax = xyxy.astype(int) # Extract individual coordinates and convert to int

        #get bounding box class ID and name
        classidx = int(detections[i].cls.item())
        classname = labels[classidx]

        #get bbox conf
        conf = detections[i].conf.item()

        if conf > 0.3:

            #draw box around obj
            color = bbox_colors[classidx % 10]
            cv2.rectangle(frame, (xmin,ymin), (xmax,ymax), color, 2)

            #draw label for obj
            label = f'{classname}: {int(conf*100)}%'
            labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_ymin = max(ymin, labelSize[1] + 10) # Make sure not to draw label too close to top of window
            cv2.rectangle(frame, (xmin, label_ymin-labelSize[1]-10), (xmin+labelSize[0], label_ymin+baseLine-10), color, cv2.FILLED) # Draw white box to put label text in
            cv2.putText(frame, label, (xmin, label_ymin-7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1) # Draw label text

            #add on to list of detected candies
            trash_detected.append(classname)

        correct_bin = ""

        for trash_name in trash_detected:
            trashbin = bin_dictionary(trash_name)






