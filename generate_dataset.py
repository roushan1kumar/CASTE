import pandas as pd
import random
import os
from datetime import datetime, timedelta

# ✅ ensure folder exists
os.makedirs("dataset", exist_ok=True)

# -------------------------
# DATA POOL
# -------------------------
names = ["Rahul Kumar", "Amit Sharma", "Sneha Devi", "Ravi Singh", "Neha Verma", "Vikash Yadav", "Priya Singh"]
castes = ["OBC", "SC", "ST", "GEN"]
states = ["UP", "BIHAR", "MP", "RAJASTHAN", "PUNJAB"]

# -------------------------
# RANDOM DOB GENERATOR
# -------------------------
def random_dob():
    start = datetime(1980, 1, 1)
    end = datetime(2005, 1, 1)
    return (start + timedelta(days=random.randint(0, (end - start).days))).strftime("%d-%m-%Y")

# -------------------------
# GENERATE DATA
# -------------------------
data = []

for i in range(10000):

    name = random.choice(names)
    dob = random_dob()
    caste = random.choice(castes)
    reg_no = f"REG{random.randint(10000, 99999)}"
    state = random.choice(states)
    income = random.randint(100000, 800000)

    # label: 1 = real, 0 = fake
    label = 1

    # 30% fake data
    if random.random() < 0.3:
        label = 0
        caste = random.choice(castes)
        reg_no = f"FAKE{random.randint(10000, 99999)}"

    data.append([name, dob, caste, reg_no, state, income, label])

# -------------------------
# CREATE DATAFRAME
# -------------------------
df = pd.DataFrame(data, columns=[
    "Name",
    "DOB",
    "Caste",
    "Registration_No",
    "State",
    "Income",
    "Label"
])

# -------------------------
# SAVE CSV
# -------------------------
file_path = "dataset/dataset.csv"
df.to_csv(file_path, index=False)

# -------------------------
# DEBUG INFO
# -------------------------
print("✅ Dataset created successfully!")
print("📁 Location:", file_path)
print("📊 Total rows:", len(df))
print(df.head())