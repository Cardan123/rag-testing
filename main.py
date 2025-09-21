"""
Main script for RAG system evaluation using RAGAS and DeepEval
"""
import argparse
import logging
from pathlib import Path
import json
from typing import Optional, Dict, Any
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

from config import config
from rag_system import RAGSystem, create_rag_system
from ragas_evaluation import RAGASEvaluator
from deepeval_evaluation import DeepEvalEvaluator
from comparison import compare_frameworks, visualize_comparison

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_rag_system(
    documents_path: Optional[str] = None,
    reset: bool = False
) -> RAGSystem:
    """
    Set up the RAG system
    
    Args:
        documents_path: Path to documents to load
        reset: Whether to reset the vector store
        
    Returns:
        Initialized RAG system
    """
    logger.info("Setting up RAG system...")
    
    rag_system = RAGSystem()
    
    if reset:
        logger.info("Resetting vector store...")
        rag_system.reset_vectorstore()
    
    if documents_path:
        logger.info(f"Loading documents from {documents_path}")
        rag_system.initialize_from_documents(documents_path)
    elif config.chroma_persist_dir.exists() and any(config.chroma_persist_dir.iterdir()):
        logger.info("Loading existing vector store...")
        rag_system.load_vectorstore()
        rag_system.setup_qa_chain()
    else:
        # Load default documents
        default_docs_path = config.documents_dir
        if default_docs_path.exists() and any(default_docs_path.iterdir()):
            logger.info(f"Loading default documents from {default_docs_path}")
            rag_system.initialize_from_documents(str(default_docs_path))
        else:
            logger.warning("No documents found. Please provide documents to index.")
    
    return rag_system


def run_ragas_evaluation_pipeline(
    rag_system: RAGSystem,
    test_dataset_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Run RAGAS evaluation pipeline
    
    Args:
        rag_system: The RAG system to evaluate
        test_dataset_path: Path to test dataset
        
    Returns:
        RAGAS evaluation results
    """
    logger.info("\n" + "="*60)
    logger.info("Running RAGAS Evaluation")
    logger.info("="*60)
    
    evaluator = RAGASEvaluator(rag_system)
    results = evaluator.evaluate(test_dataset_path)
    evaluator.print_summary()
    
    return results


def run_deepeval_evaluation_pipeline(
    rag_system: RAGSystem,
    test_dataset_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Run DeepEval evaluation pipeline
    
    Args:
        rag_system: The RAG system to evaluate
        test_dataset_path: Path to test dataset
        
    Returns:
        DeepEval evaluation results
    """
    logger.info("\n" + "="*60)
    logger.info("Running DeepEval Evaluation")
    logger.info("="*60)
    
    evaluator = DeepEvalEvaluator(rag_system)
    results = evaluator.evaluate(test_dataset_path)
    evaluator.print_summary()
    
    return results


def run_comparison(
    ragas_results: Dict[str, Any],
    deepeval_results: Dict[str, Any],
    save_visualization: bool = True
) -> Dict[str, Any]:
    """
    Compare RAGAS and DeepEval results
    
    Args:
        ragas_results: RAGAS evaluation results
        deepeval_results: DeepEval evaluation results
        save_visualization: Whether to save comparison visualizations
        
    Returns:
        Comparison results
    """
    logger.info("\n" + "="*60)
    logger.info("Comparing RAGAS and DeepEval Results")
    logger.info("="*60)
    
    comparison = compare_frameworks(ragas_results, deepeval_results)
    
    # Print comparison summary
    print("\nFRAMEWORK COMPARISON:")
    print("-"*40)
    print(f"RAGAS Overall Score: {comparison['ragas_score']:.3f}")
    print(f"DeepEval Overall Score: {comparison['deepeval_score']:.3f}")
    print(f"Score Difference: {comparison['score_difference']:.3f}")
    
    print("\nMETRIC COMPARISON:")
    for metric, data in comparison['metric_comparison'].items():
        print(f"\n{metric}:")
        print(f"  RAGAS: {data['ragas']:.3f}")
        print(f"  DeepEval: {data['deepeval']:.3f}")
        print(f"  Difference: {data['difference']:.3f}")
    
    # Save visualization if requested
    if save_visualization:
        visualize_comparison(comparison)
    
    return comparison


def main():
    """
    Main execution function
    """
    parser = argparse.ArgumentParser(description="RAG System Evaluation Tool")
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["ragas", "deepeval", "both", "compare"],
        default="both",
        help="Evaluation mode: run RAGAS, DeepEval, both, or compare existing results"
    )
    
    parser.add_argument(
        "--documents",
        type=str,
        help="Path to documents directory or file to index"
    )
    
    parser.add_argument(
        "--test-dataset",
        type=str,
        help="Path to test dataset JSON file"
    )
    
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset the vector store before indexing"
    )
    
    parser.add_argument(
        "--ragas-results",
        type=str,
        help="Path to existing RAGAS results for comparison"
    )
    
    parser.add_argument(
        "--deepeval-results",
        type=str,
        help="Path to existing DeepEval results for comparison"
    )
    
    parser.add_argument(
        "--no-visualization",
        action="store_true",
        help="Skip creating visualization plots"
    )
    
    args = parser.parse_args()
    
    try:
        # Validate API keys
        config.validate_api_keys()
        
        if args.mode == "compare":
            # Load existing results for comparison
            if not args.ragas_results or not args.deepeval_results:
                raise ValueError("Both --ragas-results and --deepeval-results are required for comparison mode")
            
            with open(args.ragas_results, 'r') as f:
                ragas_results = json.load(f)
            
            with open(args.deepeval_results, 'r') as f:
                deepeval_results = json.load(f)
            
            run_comparison(
                ragas_results,
                deepeval_results,
                save_visualization=not args.no_visualization
            )
        
        else:
            # Set up RAG system
            rag_system = setup_rag_system(
                documents_path=args.documents,
                reset=args.reset
            )
            
            ragas_results = None
            deepeval_results = None
            
            # Run evaluations based on mode
            if args.mode in ["ragas", "both"]:
                ragas_results = run_ragas_evaluation_pipeline(
                    rag_system,
                    args.test_dataset
                )
            
            if args.mode in ["deepeval", "both"]:
                deepeval_results = run_deepeval_evaluation_pipeline(
                    rag_system,
                    args.test_dataset
                )
            
            # Run comparison if both evaluations were performed
            if args.mode == "both" and ragas_results and deepeval_results:
                run_comparison(
                    ragas_results,
                    deepeval_results,
                    save_visualization=not args.no_visualization
                )
        
        logger.info("\n" + "="*60)
        logger.info("Evaluation Complete!")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        raise


if __name__ == "__main__":
    main()
