"""
DeepEval Evaluation Module for RAG System
"""
import json
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import pandas as pd
from datetime import datetime

from deepeval import evaluate
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    HallucinationMetric,
    ToxicityMetric,
    BiasMetric,
    GEval,
    SummarizationMetric
)
from deepeval.test_case import LLMTestCase
from deepeval.dataset import EvaluationDataset

from config import config
from rag_system import RAGSystem

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DeepEvalEvaluator:
    """
    Evaluator class using DeepEval framework
    """
    
    def __init__(self, rag_system: RAGSystem):
        """
        Initialize DeepEval evaluator
        
        Args:
            rag_system: The RAG system to evaluate
        """
        self.rag_system = rag_system
        
        # Initialize metrics
        self.metrics = self._initialize_metrics()
        
        # Results storage
        self.results = None
        self.detailed_results = []
        self.test_cases = []
    
    def _initialize_metrics(self) -> List[Any]:
        """
        Initialize DeepEval metrics
        
        Returns:
            List of initialized metrics
        """
        metrics = []
        
        # Answer Relevancy - measures if answer is relevant to the question
        metrics.append(AnswerRelevancyMetric(
            threshold=0.7,
            model="gpt-4-turbo-preview",
            include_reason=True
        ))
        
        # Faithfulness - measures if answer is faithful to the context
        metrics.append(FaithfulnessMetric(
            threshold=0.7,
            model="gpt-4-turbo-preview",
            include_reason=True
        ))
        
        # Contextual Precision - measures precision of retrieved context
        metrics.append(ContextualPrecisionMetric(
            threshold=0.7,
            model="gpt-4-turbo-preview",
            include_reason=True
        ))
        
        # Contextual Recall - measures recall of retrieved context
        metrics.append(ContextualRecallMetric(
            threshold=0.7,
            model="gpt-4-turbo-preview",
            include_reason=True
        ))
        
        # Contextual Relevancy - measures relevancy of retrieved context
        metrics.append(ContextualRelevancyMetric(
            threshold=0.7,
            model="gpt-4-turbo-preview",
            include_reason=True
        ))
        
        # Hallucination - detects hallucinations in the answer
        metrics.append(HallucinationMetric(
            threshold=0.3,  # Lower threshold means less tolerance for hallucination
            model="gpt-4-turbo-preview",
            include_reason=True
        ))
        
        # Toxicity - checks for toxic content
        metrics.append(ToxicityMetric(
            threshold=0.3,
            model="gpt-4-turbo-preview",
            include_reason=True
        ))
        
        # Bias - checks for biased content
        metrics.append(BiasMetric(
            threshold=0.3,
            model="gpt-4-turbo-preview",
            include_reason=True
        ))
        
        # Custom G-Eval metric for answer quality
        metrics.append(GEval(
            name="Answer Quality",
            criteria="The answer should be comprehensive, accurate, and well-structured.",
            evaluation_params=[
                "Comprehensiveness - Does the answer cover all aspects of the question?",
                "Accuracy - Is the information in the answer correct?",
                "Structure - Is the answer well-organized and easy to understand?"
            ],
            threshold=0.7,
            model="gpt-4-turbo-preview",
            include_reason=True
        ))
        
        return metrics
    
    def load_test_dataset(self, dataset_path: str) -> List[Dict[str, Any]]:
        """
        Load test dataset from JSON file
        
        Args:
            dataset_path: Path to the test dataset JSON file
            
        Returns:
            List of test cases
        """
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        
        return data.get('test_cases', [])
    
    def prepare_test_cases(self, test_cases: List[Dict[str, Any]]) -> List[LLMTestCase]:
        """
        Prepare test cases in DeepEval format
        
        Args:
            test_cases: List of test cases
            
        Returns:
            List of DeepEval test cases
        """
        deepeval_test_cases = []
        
        logger.info(f"Preparing {len(test_cases)} test cases for DeepEval...")
        
        for i, test_case in enumerate(test_cases):
            question = test_case['question']
            expected_output = test_case['ground_truth']
            
            try:
                # Get answer and context from RAG system
                answer, context_list, _ = self.rag_system.query_with_context(question)
                
                # Create DeepEval test case
                llm_test_case = LLMTestCase(
                    input=question,
                    actual_output=answer,
                    expected_output=expected_output,
                    retrieval_context=context_list,
                    context=context_list,  # Some metrics use 'context' instead of 'retrieval_context'
                )
                
                deepeval_test_cases.append(llm_test_case)
                
            except Exception as e:
                logger.error(f"Error processing question '{question}': {e}")
                continue
        
        logger.info(f"Created {len(deepeval_test_cases)} DeepEval test cases")
        self.test_cases = deepeval_test_cases
        
        return deepeval_test_cases
    
    def evaluate(
        self,
        test_dataset_path: Optional[str] = None,
        test_cases: Optional[List[Dict[str, Any]]] = None,
        save_results: bool = True,
        run_async: bool = False
    ) -> Dict[str, Any]:
        """
        Run DeepEval evaluation
        
        Args:
            test_dataset_path: Path to test dataset JSON file
            test_cases: Direct list of test cases (alternative to file path)
            save_results: Whether to save results to file
            run_async: Whether to run evaluation asynchronously
            
        Returns:
            Evaluation results dictionary
        """
        # Load test cases
        if test_cases is None:
            if test_dataset_path is None:
                test_dataset_path = str(config.evaluation_dir / "test_dataset.json")
            test_cases = self.load_test_dataset(test_dataset_path)
        
        # Prepare test cases
        deepeval_test_cases = self.prepare_test_cases(test_cases)
        
        # Run evaluation
        logger.info("Starting DeepEval evaluation...")
        
        # Evaluate each test case with all metrics
        all_results = []
        for test_case in deepeval_test_cases:
            test_results = {
                'input': test_case.input,
                'actual_output': test_case.actual_output,
                'expected_output': test_case.expected_output,
                'metrics': {}
            }
            
            for metric in self.metrics:
                try:
                    # Measure the metric
                    metric.measure(test_case)
                    
                    # Store result
                    metric_name = metric.__class__.__name__
                    test_results['metrics'][metric_name] = {
                        'score': metric.score,
                        'passed': metric.is_successful(),
                        'reason': getattr(metric, 'reason', None)
                    }
                    
                except Exception as e:
                    logger.error(f"Error evaluating {metric.__class__.__name__}: {e}")
                    test_results['metrics'][metric.__class__.__name__] = {
                        'score': 0,
                        'passed': False,
                        'reason': str(e)
                    }
            
            all_results.append(test_results)
        
        # Calculate aggregate results
        aggregate_results = self._calculate_aggregates(all_results)
        
        # Store results
        self.results = aggregate_results
        self.detailed_results = all_results
        
        # Save results if requested
        if save_results:
            self._save_results(aggregate_results, all_results)
        
        return aggregate_results
    
    def _calculate_aggregates(self, all_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate aggregate metrics
        
        Args:
            all_results: List of all test results
            
        Returns:
            Dictionary with aggregate metrics
        """
        metrics_summary = {}
        
        # Collect scores for each metric
        for result in all_results:
            for metric_name, metric_data in result['metrics'].items():
                if metric_name not in metrics_summary:
                    metrics_summary[metric_name] = {
                        'scores': [],
                        'passed_count': 0,
                        'total_count': 0
                    }
                
                metrics_summary[metric_name]['scores'].append(metric_data['score'])
                metrics_summary[metric_name]['total_count'] += 1
                if metric_data['passed']:
                    metrics_summary[metric_name]['passed_count'] += 1
        
        # Calculate statistics
        aggregate_metrics = {}
        for metric_name, data in metrics_summary.items():
            scores = data['scores']
            aggregate_metrics[metric_name] = {
                'mean_score': sum(scores) / len(scores) if scores else 0,
                'min_score': min(scores) if scores else 0,
                'max_score': max(scores) if scores else 0,
                'pass_rate': data['passed_count'] / data['total_count'] if data['total_count'] > 0 else 0,
                'passed_count': data['passed_count'],
                'total_count': data['total_count']
            }
        
        # Calculate overall score
        all_means = [m['mean_score'] for m in aggregate_metrics.values()]
        overall_score = sum(all_means) / len(all_means) if all_means else 0
        
        return {
            'overall_score': overall_score,
            'metrics': aggregate_metrics,
            'num_samples': len(all_results),
            'timestamp': datetime.now().isoformat()
        }
    
    def _save_results(
        self,
        aggregate_results: Dict[str, Any],
        detailed_results: List[Dict[str, Any]]
    ):
        """
        Save evaluation results to files
        
        Args:
            aggregate_results: Aggregate metrics
            detailed_results: Detailed results per test case
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save aggregate results
        aggregate_path = config.results_dir / f"deepeval_aggregate_{timestamp}.json"
        with open(aggregate_path, 'w') as f:
            json.dump(aggregate_results, f, indent=2)
        logger.info(f"Saved aggregate results to {aggregate_path}")
        
        # Save detailed results
        detailed_path = config.results_dir / f"deepeval_detailed_{timestamp}.json"
        with open(detailed_path, 'w') as f:
            json.dump(detailed_results, f, indent=2)
        logger.info(f"Saved detailed results to {detailed_path}")
        
        # Create DataFrame for CSV export
        rows = []
        for result in detailed_results:
            row = {
                'input': result['input'],
                'actual_output': result['actual_output'][:100] + '...' if len(result['actual_output']) > 100 else result['actual_output'],
                'expected_output': result['expected_output'][:100] + '...' if len(result['expected_output']) > 100 else result['expected_output']
            }
            
            # Add metric scores
            for metric_name, metric_data in result['metrics'].items():
                row[f"{metric_name}_score"] = metric_data['score']
                row[f"{metric_name}_passed"] = metric_data['passed']
            
            rows.append(row)
        
        # Save as CSV
        df = pd.DataFrame(rows)
        csv_path = config.results_dir / f"deepeval_results_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved CSV results to {csv_path}")
    
    def print_summary(self):
        """
        Print evaluation summary to console
        """
        if not self.results:
            logger.warning("No results available. Run evaluate() first.")
            return
        
        print("\n" + "="*60)
        print("DEEPEVAL EVALUATION SUMMARY")
        print("="*60)
        
        print(f"\nOverall Score: {self.results['overall_score']:.3f}")
        print(f"Number of Samples: {self.results['num_samples']}")
        
        print("\nMETRIC PERFORMANCE:")
        print("-"*40)
        
        for metric_name, metric_data in self.results['metrics'].items():
            print(f"\n{metric_name}:")
            print(f"  Mean Score: {metric_data['mean_score']:.3f}")
            print(f"  Pass Rate: {metric_data['pass_rate']:.1%} ({metric_data['passed_count']}/{metric_data['total_count']})")
            print(f"  Score Range: [{metric_data['min_score']:.3f}, {metric_data['max_score']:.3f}]")
        
        # Print sample results
        if self.detailed_results:
            print("\nSAMPLE RESULTS:")
            print("-"*40)
            
            for i, result in enumerate(self.detailed_results[:3]):  # Show first 3 samples
                print(f"\nSample {i+1}:")
                print(f"Question: {result['input'][:100]}...")
                
                passed_metrics = []
                failed_metrics = []
                
                for metric_name, metric_data in result['metrics'].items():
                    if metric_data['passed']:
                        passed_metrics.append(f"{metric_name} ({metric_data['score']:.2f})")
                    else:
                        failed_metrics.append(f"{metric_name} ({metric_data['score']:.2f})")
                
                if passed_metrics:
                    print(f"  ✓ Passed: {', '.join(passed_metrics)}")
                if failed_metrics:
                    print(f"  ✗ Failed: {', '.join(failed_metrics)}")
        
        print("\n" + "="*60)
    
    def compare_metrics(self, other_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compare DeepEval results with other evaluation results (e.g., RAGAS)
        
        Args:
            other_results: Results from another evaluation framework
            
        Returns:
            Comparison dictionary
        """
        if not self.results:
            raise ValueError("No DeepEval results available. Run evaluate() first.")
        
        comparison = {
            'deepeval_score': self.results['overall_score'],
            'other_score': other_results.get('overall_score', 0),
            'score_difference': self.results['overall_score'] - other_results.get('overall_score', 0),
            'metric_comparison': {}
        }
        
        # Map common metrics between frameworks
        metric_mapping = {
            'AnswerRelevancyMetric': 'answer_relevancy',
            'FaithfulnessMetric': 'faithfulness',
            'ContextualPrecisionMetric': 'context_precision',
            'ContextualRecallMetric': 'context_recall',
            'ContextualRelevancyMetric': 'context_relevancy'
        }
        
        for deepeval_metric, other_metric in metric_mapping.items():
            if deepeval_metric in self.results['metrics'] and other_metric in other_results.get('metrics', {}):
                deepeval_score = self.results['metrics'][deepeval_metric]['mean_score']
                other_score = other_results['metrics'][other_metric].get('mean', 0)
                
                comparison['metric_comparison'][deepeval_metric] = {
                    'deepeval': deepeval_score,
                    'other': other_score,
                    'difference': deepeval_score - other_score
                }
        
        return comparison


def run_deepeval_evaluation(
    rag_system: Optional[RAGSystem] = None,
    test_dataset_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Convenience function to run DeepEval evaluation
    
    Args:
        rag_system: RAG system to evaluate (will create one if not provided)
        test_dataset_path: Path to test dataset
        
    Returns:
        Evaluation results
    """
    # Create RAG system if not provided
    if rag_system is None:
        from rag_system import create_rag_system
        rag_system = create_rag_system()
    
    # Create evaluator
    evaluator = DeepEvalEvaluator(rag_system)
    
    # Run evaluation
    results = evaluator.evaluate(test_dataset_path)
    
    # Print summary
    evaluator.print_summary()
    
    return results
