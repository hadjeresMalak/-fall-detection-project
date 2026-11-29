Elderly Remote Assistance - live demo with your trained models

1. Install Python 3.10+ then:   pip install -r requirements.txt
2. Run:                         python app.py
3. Open:                        http://127.0.0.1:5000

Models used (folder models/): cnn_fall.keras + cnn_norm.npz (8 features, 30 frames),
lstm_routine.keras, random_forest_alert.joblib. Examples come from example_windows.npz and example_days.npz.
The Random Forest was saved with scikit-learn 1.6.1; install that version if you see a version warning.
