class Coordinator:
    """Coordinator: asks each agent for its report, then gives them to the Decision Agent."""

    @classmethod
    def build(cls, fall_agent, routine_agent, decision_agent):
        c = cls()
        c.fall, c.routine, c.decision = fall_agent, routine_agent, decision_agent
        return c

    def handle(self, window, day, inactivity_min):
        fr = self.fall.report(window)
        rr = self.routine.report(day)
        label, conf = self.decision.decide(fr, rr, inactivity_min)
        log = "\n".join([
            f"{self.fall.name}: probability {fr['fall_probability']:.2f} -> {'FALL SUSPECTED' if fr['fall_suspected'] else 'no fall'}",
            f"{self.routine.name}: score {rr['anomaly_score']:.4f} -> {'ABNORMAL routine' if rr['routine_abnormal'] else 'normal routine'}",
            f"Inactivity: {inactivity_min} min",
            f"{self.decision.name}: {label} (confidence {conf:.0%})",
        ])
        return {'decision': label, 'confidence': conf, 'fall': fr,
                'routine': rr, 'inactivity_min': inactivity_min, 'log': log}
