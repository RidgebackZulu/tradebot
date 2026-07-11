import config


class ScoreMerger:
    """Weighted ensemble of all 5 analysis engine scores.

    Weights: Technical 30%, LSTM 20%, Informer 20%, NeuralProphet 15%, Sentiment 15%

    Modifiers:
    - Agreement bonus (+15%): 4+ engines agree on direction
    - Divergence penalty (-20%): Strong signals in opposite directions

    Engines in self.disabled_engines are excluded from the final merge
    but still run and display their scores.
    """

    BASE_WEIGHTS = {
        "technical": config.WEIGHT_TECHNICAL,
        "lstm": config.WEIGHT_LSTM,
        "informer": config.WEIGHT_INFORMER,
        "neuralprophet": config.WEIGHT_NEURALPROPHET,
        "sentiment": config.WEIGHT_SENTIMENT,
    }

    def __init__(self):
        self.disabled_engines = set()

    def merge(self, scores):
        """Merge all engine scores into final -100..+100 score.

        Args:
            scores: dict of {engine_name: score_or_None}
        Returns:
            float: merged score clamped to [-100, +100]
        """
        # Weighted average (skip None/failed engines AND disabled engines)
        weighted_sum = 0.0
        total_weight = 0.0

        for engine, weight in self.BASE_WEIGHTS.items():
            if engine in self.disabled_engines:
                continue
            score = scores.get(engine)
            if score is None:
                continue
            weighted_sum += score * weight
            total_weight += weight

        if total_weight == 0:
            return 0.0

        base_score = weighted_sum / total_weight

        # Agreement bonus: 4+ active engines agree on direction (score > 10 or < -10)
        active_scores = [
            s for e, s in scores.items()
            if s is not None and e not in self.disabled_engines
        ]
        positive = sum(1 for s in active_scores if s > 10)
        negative = sum(1 for s in active_scores if s < -10)

        if len(active_scores) >= 4 and (positive >= 4 or negative >= 4):
            base_score *= 1.15

        # Divergence penalty: strong conflicting signals
        if positive >= 2 and negative >= 2:
            max_abs = max(abs(s) for s in active_scores)
            if max_abs > 50:
                base_score *= 0.80

        return round(max(-100.0, min(100.0, base_score)), 2)
