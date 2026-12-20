import json
from client import FORMAT, probability

class Predictor:
    def __init__(self, client):
        self.client = client

    def predict(self, observation, history, candidate_actions):
        prompt = (observation['goal']+' Images oldest to current. '+FORMAT+
                  ' Forecast probability of task success within each proposed sequence.'
                  ' Return JSON mapping each candidate ID directly to a probability in [0,1]. '+
                  json.dumps(dict(current=observation['q'], candidates=candidate_actions)))
        values = self.client.ask(prompt, [*history, observation['image']])
        if not isinstance(values,dict) or values.keys() != candidate_actions.keys():
            raise ValueError('candidate mismatch')
        return {k:probability(v) for k,v in values.items()}
