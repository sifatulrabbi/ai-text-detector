class KeywordScorer:
    def __init__(self, weights=None, base=-5.0):
        self.weights = weights or {"leveraged": 4.0, "seamless": 3.0}
        self.base = base
        self.calls = []

    def score(self, texts):
        self.calls.append(list(texts))
        return [self.base + sum(w * t.lower().count(k) for k, w in self.weights.items()) for t in texts]
