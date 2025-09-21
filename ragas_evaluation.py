"""
RAGAS Evaluation Module for RAG System
"""
import json
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import pandas as pd
from datetime import datetime

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    context_relevancy,
    answer_similarity,
    answer_correctness
)
from ragas.metrics.critique import harmfulness
from datasets import Dataset

from config import config
from rag_system import RAGSystem

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGASEvaluator:
    """
    Evaluator class using RAGAS framework
    """
    
    def __init__(self, rag_system: RAGSystem):
        """
        Initialize RAGAS evaluator
        
        Args:
            rag_system: The RAG system to evaluate
        """
        self.rag_system = rag_system
        
        # Define metrics to use
        self.metrics = [
            faithfulness,           # Measures factual consistency of answer with context
            answer_relevancy,       # Measures how relevant the answer is to the question
            context_precision,      # Measures signal-to-noise ratio in retrieved contexts
            context_recall,         # Measures if all relevant info is retrieved
            context_relevancy,      # Measures relevancy of retrieved context
            answer_similarity,      # Semantic similarity between answer and ground truth
            answer_correctness,     # Correctness of answer compared to ground truth
        ]
        
        # Results storage
        self.results = None
        self.detailed_results = []
    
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
    
    def prepare_ragas_dataset(self, test_cases: List[Dict[str, Any]]) -> Dataset:
        """
        Prepare dataset in RAGAS format
        
        Args:
            test_cases: List of test cases
            
        Returns:
            Dataset in RAGAS format
        """
        questions = []
        answers = []
        contexts = []
        ground_truths = []
        
        logger.info(f"Preparing {len(test_cases)} test cases for evaluation...")
        
        for test_case in test_cases:
            question = test_case['question']
            ground_truth = test_case['ground_truth']
            
            # Get answer and context from RAG system
            try:
                answer, context_list, _ = self.rag_system.query_with_context(question)
                
                questions.append(question)
                answers.append(answer)
                contexts.append(context_list)
                ground_truths.append(ground_truth)
                
            except Exception as e:
                logger.error(f"Error processing question '{question}': {e}")
                continue
        
        # Create dataset
        data_dict = {
            'question': questions,
            'answer': answers,
            'contexts': contexts,
            'ground_truth': ground_truths
        }
        
        dataset = Dataset.from_dict(data_dict)
        logger.info(f"Created RAGAS dataset with {len(dataset)} samples")
        
        return dataset
    
    def evaluate(
        self,
        test_dataset_path: Optional[str] = None,
        test_cases: Optional[List[Dict[str, Any]]] = None,
        save_results: bool = True
    ) -> Dict[str, Any]:
        """
        Run RAGAS evaluation
        
        Args:
            test_dataset_path: Path to test dataset JSON file
            test_cases: Direct list of test cases (alternative to file path)
            save_results: Whether to save results to file
            
        Returns:
            Evaluation results dictionary
        """
        # Load test cases
        if test_cases is None:
            if test_dataset_path is None:
                test_dataset_path = str(config.evaluation_dir / "test_dataset.json")
            test_cases = self.load_test_dataset(test_dataset_path)
        
        # Prepare dataset
        dataset = self.prepare_ragas_dataset(test_cases)
        
        # Run evaluation
        logger.info("Starting RAGAS evaluation...")
        self.results = evaluate(
            dataset=dataset,
            metrics=self.metrics,
        )
        
        # Convert to dictionary
        results_dict = self.results.to_pandas().to_dict()
        
        # Calculate aggregate scores
        aggregate_results = self._calculate_aggregates(results_dict)
        
        # Store detailed results
        self.detailed_results = self._prepare_detailed_results(dataset, results_dict)
        
        # Save results if requested
        if save_results:
            self._save_results(aggregate_results, self.detailed_results)
        
        return aggregate_results
    
    def _calculate_aggregates(self, results_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate aggregate metrics
        
        Args:
            results_dict: Raw results dictionary
            
        Returns:
            Dictionary with aggregate metrics
        """
        metrics_data = {}
        
        # Extract metric scores
        for metric in self.metrics:
            metric_name = metric.name
            if metric_name in results_dict:
                scores = list(results_dict[metric_name].values())
                metrics_data[metric_name] = {
                    'mean': sum(scores) / len(scores) if scores else 0,
                    'min': min(scores) if scores else 0,
                    'max': max(scores) if scores else 0,
                    'scores': scores
                }
        
        # Overall score (average of all metrics)
        all_means = [m['mean'] for m in metrics_data.values()]
        overall_score = sum(all_means) / len(all_means) if all_means else 0
        
        return {
            'overall_score': overall_score,
            'metrics': metrics_data,
            'num_samples': len(list(results_dict.values())[0]) if results_dict else 0,
            'timestamp': datetime.now().isoformat()
        }
    
    def _prepare_detailed_results(
        self,
        dataset: Dataset,
        results_dict: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Prepare detailed results for each test case
        
        Args:
            dataset: RAGAS dataset
            results_dict: Results dictionary
            
        Returns:
            List of detailed results per test case
        """
        detailed = []
        
        for i in range(len(dataset)):
            result = {
                'index': i,
                'question': dataset[i]['question'],
                'answer': dataset[i]['answer'],
                'ground_truth': dataset[i]['ground_truth'],
                'contexts': dataset[i]['contexts'],
                'metrics': {}
            }
            
            # Add metric scores
            for metric in self.metrics:
                metric_name = metric.name
                if metric_name in results_dict:
                    result['metrics'][metric_name] = results_dict[metric_name].get(i, None)
            
            detailed.append(result)
        
        return detailed
    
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
        aggregate_path = config.results_dir / f"ragas_aggregate_{timestamp}.json"
        with open(aggregate_path, 'w') as f:
            json.dump(aggregate_results, f, indent=2)
        logger.info(f"Saved aggregate results to {aggregate_path}")
        
        # Save detailed results
        detailed_path = config.results_dir / f"ragas_detailed_{timestamp}.json"
        with open(detailed_path, 'w') as f:
            json.dump(detailed_results, f, indent=2)
        logger.info(f"Saved detailed results to {detailed_path}")
        
        # Save as CSV for easy viewing
        df = pd.DataFrame(detailed_results)
        csv_path = config.results_dir / f"ragas_results_{timestamp}.csv"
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
        print("RAGAS EVALUATION SUMMARY")
        print("="*60)
        
        df = self.results.to_pandas()
        
        # Print overall metrics
        print("\nOVERALL METRICS:")
        print("-"*40)
        
        for metric in self.metrics:
            metric_name = metric.name
            if metric_name in df.columns:
                scores = df[metric_name].dropna()
                if len(scores) > 0:
                    print(f"{metric_name:25} Mean: {scores.mean():.3f} | "
                          f"Min: {scores.min():.3f} | Max: {scores.max():.3f}")
        
        # Print sample-wise results
        print("\nSAMPLE-WISE RESULTS:")
        print("-"*40)
        
        for i, row in df.iterrows():
            print(f"\nSample {i+1}:")
            print(f"Question: {row['question'][:100]}...")
            
            for metric in self.metrics:
                metric_name = metric.name
                if metric_name in df.columns and pd.notna(row[metric_name]):
                    print(f"  {metric_name}: {row[metric_name]:.3f}")
        
        print("\n" + "="*60)
    
    def compare_with_baseline(
        self,
        baseline_results_path: str
    ) -> Dict[str, Any]:
        """
        Compare current results with baseline
        
        Args:
            baseline_results_path: Path to baseline results JSON
            
        Returns:
            Comparison dictionary
        """
        with open(baseline_results_path, 'r') as f:
            baseline = json.load(f)
        
        if not self.results:
            raise ValueError("No current results available. Run evaluate() first.")
        
        comparison = {
            'improvements': {},
            'regressions': {},
            'unchanged': {}
        }
        
        current_df = self.results.to_pandas()
        
        for metric in self.metrics:
            metric_name = metric.name
            if metric_name in current_df.columns:
                current_mean = current_df[metric_name].mean()
                baseline_mean = baseline['metrics'].get(metric_name, {}).get('mean', 0)
                
                diff = current_mean - baseline_mean
                
                if diff > 0.01:  # Improvement threshold
                    comparison['improvements'][metric_name] = {
                        'current': current_mean,
                        'baseline': baseline_mean,
                        'difference': diff
                    }
                elif diff < -0.01:  # Regression threshold
                    comparison['regressions'][metric_name] = {
                        'current': current_mean,
                        'baseline': baseline_mean,
                        'difference': diff
                    }
                else:
                    comparison['unchanged'][metric_name] = {
                        'current': current_mean,
                        'baseline': baseline_mean,
                        'difference': diff
                    }
        
        return comparison


def run_ragas_evaluation(
    rag_system: Optional[RAGSystem] = None,
    test_dataset_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Convenience function to run RAGAS evaluation
    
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
    evaluator = RAGASEvaluator(rag_system)
    
    # Run evaluation
    results = evaluator.evaluate(test_dataset_path)
    
    # Print summary
    evaluator.print_summary()
    
    return results
