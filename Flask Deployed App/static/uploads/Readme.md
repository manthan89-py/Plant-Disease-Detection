
#### Why this folder ?
At the Runtime what ever local image will test that are saved in this folder and use this folder path in model prediction phase. 

# 🏗️ Project Architecture
```
Plant-Disease-Detection
│
├── Flask Deployed App
│   ├── app.py                 # Flask backend
│   ├── CNN.py                 # Model training and prediction logic
│   ├── requirements.txt       # Python dependencies
│   ├── Procfile               # Deployment configuration
│   ├── disease_info.csv       # Disease descriptions
│   ├── supplement_info.csv    # Treatment recommendations
│   │
│   ├── static/
│   │   └── uploads/            # Uploaded images
│   │
│   └── templates/
│       ├── base.html
│       ├── index.html
│       ├── result.html
│
├── Images/                     # Sample dataset images
└── README.md

