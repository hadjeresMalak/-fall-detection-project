import pandas as pd
import joblib

class DecisionAgent:
    """Decision Agent: loads the trained Random Forest and decides who to alert."""
    name = "Decision Agent (Random Forest)"
    LABELS = ['NO ALERT', 'ALERT RELATIVES', 'ALERT SAMU']

    @classmethod
    def load(cls, path):
        agent = cls()
        agent.model = joblib.load(path)
        return agent

    def decide(self, fall_report, routine_report, inactivity_min):
        x = pd.DataFrame([[fall_report['fall_probability'],
                           routine_report['anomaly_score'],
                           inactivity_min]],
                         columns=['fall_probability', 'anomaly_score', 'inactivity_min'])
        k = int(self.model.predict(x)[0])
        conf = float(self.model.predict_proba(x)[0].max())
        return self.LABELS[k], conf
