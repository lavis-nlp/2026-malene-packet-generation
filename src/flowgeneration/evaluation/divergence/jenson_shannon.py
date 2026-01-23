
from flowgeneration.evaluation.evaluator_abcs import EvaluatorComparisonBased


class JensonShannonDivergence(EvaluatorComparisonBased):

    def eval(self, generated_data, reference_data):
        # TODO: Packet-level oder Flow-Level?
        pass
