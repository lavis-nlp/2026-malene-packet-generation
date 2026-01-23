from abc import ABC, abstractmethod

class Evaluator(ABC):
    @abstractmethod
    def eval(self, generated_data):
        """
        Evaluate the generated data.
        
        Parameters:
            generated_data (Any): The data you've generated.
        
        Returns:
            dict: Evaluation score or metrics.
        """
        pass
        


class EvaluatorComparisonBased(ABC):
    @abstractmethod
    def eval(self, generated_data, reference_data):
        """
        Evaluate the generated data.
        
        Parameters:
            generated_data (Any): The data you've generated.
            reference_data (Any, optional): Real data or labels to compare against.
        
        Returns:
            dict: Evaluation score or metrics.
        """
        pass
