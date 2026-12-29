# Trash Sorting with YOLO26
# IN PROGRESS

This program will allow the user to point a camera (such as an iPhone, with Continuity Camera or their laptop camera) at an item of trash; a YOLO26 model detects it and labels it, and the label maps to Recyclable, Compost, or Garbage using rules from the user's city/county. 

*maybe the end usecase can be a very lightweight novelty item on trashcan that scans whats about to go in and tells if its right/wrong (camera turns on when pedal pressed to open can?) something with UC Irvine bins maybe*

---

## 1. Set up env

Requires Python 3.13

```bash
git clone https://github.com/jacobtsang88/trashsorting.git
cd trashsorting
python3 -m venv .venv
source .venv/bin/activate          
pip install -r requirements.txt
```


## 2. Check the camera

```bash
yolo predict model=yolo26n.pt source=1 show=True #change source num around if webcam not found
```


## 3. Download TACO

1. Download TACO.zip from https://github.com/pedropro/TACO
2. Extract only its `data/` folder into the repo, otherwise some weird folder nesting happens in training

```bash
mkdir -p data/raw/taco
cd data/raw/taco
unzip -q ~/Downloads/TACO.zip 'TACO/data/*' -x '*/.DS_Store'
cd ../../..
```

## 4. Convert TACO to YOLO format

```bash
python scripts/convert_taco.py              # add --overwrite to rebuild
```


## 5. Train in Google Colab

**re-Zip the dataset**:

```bash
cd data
zip -r -0 ~/Downloads/taco_yolo.zip taco_yolo -x "*.DS_Store"
cd ..
```

- (`-0` = no compression: JPEGs are already compressed, so zipping is much faster)

**Upload** `taco_yolo.zip` to **My Drive** in Google Drive.

then, just follow this tutorial from Edje Electronics:

**video**
https://www.youtube.com/watch?v=r0RspiLG260

---

**Colab notebook**
https://colab.research.google.com/github/EdjeElectronics/Train-and-Deploy-YOLO-Models/blob/main/Train_YOLO_Models.ipynb
at the end, check that you have a my_model.zip downloaded and unzipped. You need this dir, since my scripts rely on the weights (my_model.pt) being in there.

---


## 6. Run the model live

you can either do:
---
**Ultralytics command line**

```bash
yolo predict model=models/my_model.pt source=1 show=True
```
---

or:
---
**use  tutorial's `yolo_detect.py`** (draws boxes, counts objects, shows FPS):

```bash
curl -o yolo_detect.py https://raw.githubusercontent.com/EdjeElectronics/Train-and-Deploy-YOLO-Models/refs/heads/main/yolo_detect.py
cd my_model
python yolo_detect.py --model my_model.pt --source usb0 --resolution 1280x720
```

**NOTE:**
- for `--source usb1` = camera number 1, just iterate through 0,1,2 till u find cam u want 
