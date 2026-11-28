import numpy as np
from tensorflow import keras

class FallAgent:
    """Fall Agent: loads the trained CNN and estimates the fall probability
    of a window of 30 frames (8 silhouette features per frame)."""
    name = "Fall Agent (CNN)"
    THRESHOLD = 0.2

    @classmethod
    def load(cls, model_path, norm_path):
        agent = cls()
        agent.model = keras.models.load_model(model_path)
        n = np.load(norm_path)
        agent.mu, agent.sd = n['mu'], n['sd']
        return agent

    def report(self, window):
        w = (np.asarray(window, dtype='float32').reshape(1, 30, 8) - self.mu) / self.sd
        p = float(self.model.predict(w, verbose=0)[0, 0])
        return {'fall_probability': p, 'fall_suspected': p > self.THRESHOLD}
