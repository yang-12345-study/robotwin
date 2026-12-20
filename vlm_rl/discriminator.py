import json
from client import FORMAT, probability

class Discriminator:
    def __init__(self, client):
        self.client = client

    def judge(self, observation_before, observation_after, executed_action):
        prompt = (observation_before['goal']+' Images show before and after. '+(FORMAT if executed_action is not None else '')+
                  ' Estimate whether the goal was achieved by the last image. Return JSON with'
                  ' p (success probability 0 to 1) and reason (brief visual evidence or failure). '+
                  (json.dumps(executed_action) if executed_action is not None else ''))
        result = self.client.ask(prompt,[observation_before['image'],observation_after])
        probability(result['p'])
        if not isinstance(result['reason'],str) or not result['reason'].strip():
            raise ValueError('missing evidence')
        return result
