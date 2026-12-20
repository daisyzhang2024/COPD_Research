import rarfile
import pandas as pd

# Open the .rar archive
with rarfile.RarFile("Cough-COPD(CC).rar") as rf:
    # See what files are inside
    print(rf.namelist())
    
    # Extract all files to a folder
    rf.extractall("./extracted_data")

# Read the extracted dataset
df = pd.read_csv("./extracted_data/data.csv")
print(df.head())
