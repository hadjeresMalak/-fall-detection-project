# Elderly Remote Assistance: Fall Detection and Daily Routine Monitoring

Project 15: tele-assistance for elderly people living alone.
The system uses motion data only (no camera images, privacy-friendly) and decides
whether to alert nobody, the relatives, or the emergency services (SAMU).

## Architecture (multi-agent)

| Agent | Model | Role |
|---|---|---|
| Fall Agent | 1D CNN | Fall probability from 30 frames of silhouette features |
| Routine Agent | LSTM autoencoder | Anomaly score of the person's day (24 hours) |
| Decision Agent | Random Forest | Combines both scores and inactivity time: no alert / relatives / SAMU |
| Coordinator | Python class | Asks each agent for its report and passes them to the Decision Agent |

## Datasets

- UR Fall Detection (features extracted from depth maps, camera 0): 30 fall and 40 ADL sequences.
- Human Activity Recognition with Smartphones (UCI HAR, Kaggle): 30 volunteers, 6 activities.

The daily routines and the abnormal days are simulated from labelled activity
windows, because no public dataset of real home routines exists.

## Results

| Part | Result |
|---|---|
| Activity classifier (Random Forest, UCI HAR) | 97.1% accuracy on unseen volunteers |
| CNN fall detection | Recall 74.5% at threshold 0.5; 90.2% at threshold 0.2 (precision 28.4%) |
| LSTM routine anomaly detection | 9% false alarms on normal days; all simulated anomalies detected (AUC 1.0, optimistic because the anomalies are simulated and obvious) |
| Random Forest alert decision | 93.5% accuracy on 600 test scenarios; SAMU recall 90.4% |

## Repository structure

- `notebooks/`: 01_cnn_fall, 02_lstm_routine, 03_random_forest, 04_agents_demo (agents and Gradio demo)
- `agents/`: agent_fall.py, agent_routine.py, agent_decision.py, coordinator.py
- `models/`: trained models (cnn_fall.keras, cnn_norm.npz, lstm_routine.keras, random_forest_alert.joblib) and example data
- `app.py` and `index.html`: local web interface running the trained models
- `requirements.txt`: Python dependencies

## How to run the web interface

1. Install Python 3.10 to 3.13 (TensorFlow does not support Python 3.14 yet).
2. Install the dependencies: `pip install -r requirements.txt`
3. The Random Forest was saved with scikit-learn 1.6.1: `pip install scikit-learn==1.6.1`
4. Start the server: `python app.py`
5. Open http://127.0.0.1:5000 and choose a scenario.

## Limitations

- Routines and anomalies are simulated, so the LSTM and Random Forest results are optimistic.
- The fall test set is small (6 fall sequences).
- The alert rules used to train the Random Forest were defined by the authors, not taken from real emergency data.
- Academic demo, not a medical device.

## Authors

Person A and Person B (replace with your names).