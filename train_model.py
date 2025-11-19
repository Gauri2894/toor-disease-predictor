import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("toor_dataset_maharashtra.csv")

# Clean column names
df.columns = df.columns.str.strip()

# Create encoders
le_crop = LabelEncoder()
le_stage = LabelEncoder()
le_disease = LabelEncoder()

# Fit encoders
df['crop_encoded'] = le_crop.fit_transform(df['Crop Name'])
df['stage_encoded'] = le_stage.fit_transform(df['Stage'])
df['disease_encoded'] = le_disease.fit_transform(df['Disease'])

# Features
X = df[['crop_encoded', 'stage_encoded']]
y = df['disease_encoded']

# Train Model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)

# Save files
pickle.dump(model, open("toor_model.pkl", "wb"))
pickle.dump(le_crop, open("le_crop.pkl", "wb"))
pickle.dump(le_stage, open("le_stage.pkl", "wb"))
pickle.dump(le_disease, open("le_disease.pkl", "wb"))

print("Training complete. Files saved.")
