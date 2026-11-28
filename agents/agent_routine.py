import numpy as np
from tensorflow import keras

class RoutineAgent:
    """Routine Agent: loads the trained LSTM autoencoder and scores a daily routine.
    A high reconstruction error means the day is abnormal."""
    name = "Routine Agent (LSTM)"
    THRESHOLD = 0.01343

    @classmethod
    def load(cls, model_path):
        agent = cls()
        agent.model = keras.models.load_model(model_path)
        return agent

    def report(self, day):
        day = np.asarray(day, dtype='float32').reshape(1, 24, 4)
        rec = self.model.predict(day, verbose=0)
        score = float(np.mean((rec - day) ** 2))
        return {'anomaly_score': score, 'routine_abnormal': score > self.THRESHOLD}
