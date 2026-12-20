import json

class Selector:
    def __init__(self, client):
        self.client = client

    def select(self, candidate_actions, predict_result):
        if candidate_actions.keys() != predict_result.keys():
            raise ValueError('unmatched candidates')
        result = self.client.ask('Choose one candidate to maximize predicted task success. '
            'Return JSON with only key choice and the candidate ID. '+json.dumps(
                dict(actions=candidate_actions,probabilities=predict_result)), [])
        if result['choice'] not in candidate_actions:
            raise ValueError('invalid choice')
        return result['choice']
