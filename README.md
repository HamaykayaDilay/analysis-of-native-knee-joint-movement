# File structure set up
The code expects the following file structure:

- specify a source directory in `main.py`
- in that source directory, the following folders are expected:
  - numeric folders (like 01/, 02/, 03/... containing repetition folders with the naming pattern 'DFGKJL_{patient_nr}\_{activity}\_{checkup}\_{side}\_{repetition}_{status}*'.
    - the repetition folders in turn need to contain the motion-files named after the pattern 'DFGKJL_{patient_nr}\_{activity}\_{checkup}\_{side}\_{repetition}_{bone}.motion'.
    - in the patient folder, there need to be the subfolders 'Shapesleft' and 'Shapesright' which contain the surface files of femur and tibia named 'FemurTrans.surf' and 'TibiaTrans.surf' as well as the transformations to the reference tibia 'Trans.dat' each.
    - if a configuration is desired, a configuration-file needs to be placed  in the patient folder named 'config.dat'
   
Alternatively, the functions in `utils\load.py` can be edited.


# Setup of the repository

After setting up a virtual environment (every os has different commands so please look up the internet for this process) you can use 
```pip install -r requrements.txt```
to get all the required packages.
