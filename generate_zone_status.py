import pandas as pd
import numpy as np

zones = [
    "Lobby",
    "Offices",
    "Server Room",
    "Cafeteria",
    "Labs",
    "Conference Rooms",
    "Parking",
    "Data Center",
    "Storage",
    "Reception"
]

loads = np.random.uniform(40,250,len(zones))

df = pd.DataFrame({
    "Zone": zones,
    "Current Load (kW)": loads
})

df.to_excel(
    "Zone_Status.xlsx",
    index=False
)

print("Zone status dataset created")