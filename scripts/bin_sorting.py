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
bin_dictionary = ?

#load model
model = YOLO(model_path, task='detect')
labels = model.names

