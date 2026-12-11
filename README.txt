# ISIC 2018 Task 3 - Dataset files for DermaCNN

This folder contains the three ISIC 2018 Task 3 archives already supplied:
- Training Ground Truth CSV
- Validation Ground Truth CSV
- Validation Input images

## Folder layout

data/ISIC2018/
  Training_GroundTruth/
    ISIC2018_Task3_Training_GroundTruth.csv
  Validation_GroundTruth/
    ISIC2018_Task3_Validation_GroundTruth.csv
  Validation_Input/
    ISIC_*.jpg

## Important: Training images are not included yet

The Training Input images (about 10,015 images) are a separate archive and were not among these three files. Add them later under:

data/ISIC2018/Training_Input/

The backend must not claim that training can start until it finds and matches the training images to the Training Ground Truth CSV.

## Suggested paths for backend

TRAIN_CSV = data/ISIC2018/Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv
VAL_CSV   = data/ISIC2018/Validation_GroundTruth/ISIC2018_Task3_Validation_GroundTruth.csv
VAL_DIR   = data/ISIC2018/Validation_Input/

When the Training Input archive is available, extract its JPG files into:
data/ISIC2018/Training_Input/

Keep the ISIC attribution and license files included in each source archive.
