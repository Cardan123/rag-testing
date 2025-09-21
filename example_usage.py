"""
Example usage script for RAG Evaluation System
This script demonstrates various ways to use the evaluation system
"""

import os
import sys
from pathlib import Path
import json
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from rag_system import RAGSystem, create_rag_system
from ragas_evaluation import RAGASEvaluator
from deepeval_evaluation import DeepEvalEvaluator
from comparison import compare_frameworks, visualize_comparison, generate_report


def example_1_basic_rag_usage():
    """
    Example 1: Basic RAG system usage
    """
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic RAG System Usage")
    print("="*60)
    
    # Create RAG system
    rag = RAGSystem()
    
    # Load documents
    docs_path = "data/documents"
    print(f"\nLoading documents from {docs_path}...")
    rag.initialize_from_documents(docs_path)
    
    # Make queries
    questions = [
        "What is artificial intelligence?",
        "What are the types of machine learning?",
        "What is overfitting?",
    ]
    
    for question in questions:
        print(f"\nQuestion: {question}")
        response = rag.query(question)
        print(f"Answer: {response['answer'][:200]}...")
        print(f"Sources: {len(response['source_documents'])} documents")


def example_2_ragas_evaluation():
    """
    Example 2: RAGAS evaluation only
    """
    print("\n" + "="*60)
    print("EXAMPLE 2: RAGAS Evaluation")
    print("="*60)
    
    # Create RAG system
    rag = create_rag_system("data/documents")
    
    # Create RAGAS evaluator
    evaluator = RAGASEvaluator(rag)
    
    # Run evaluation
    print("\nRunning RAGAS evaluation...")
    results = evaluator.evaluate()
    
    # Print summary
    evaluator.print_summary()
    
    # Access specific metrics
    print("\nAccessing specific metrics:")
    for metric_name, metric_data in results['metrics'].items():
        print(f"  {metric_name}: {metric_data['mean']:.3f}")
    
    return results


def example_3_deepeval_evaluation():
    """
    Example 3: DeepEval evaluation only
    """
    print("\n" + "="*60)
    print("EXAMPLE 3: DeepEval Evaluation")
    print("="*60)
    
    # Create RAG system
    rag = create_rag_system("data/documents")
    
    # Create DeepEval evaluator
    evaluator = DeepEvalEvaluator(rag)
    
    # Run evaluation
    print("\nRunning DeepEval evaluation...")
    results = evaluator.evaluate()
    
    # Print summary
    evaluator.print_summary()
    
    # Access specific metrics
    print("\nMetric pass rates:")
    for metric_name, metric_data in results['metrics'].items():
        print(f"  {metric_name}: {metric_data['pass_rate']:.1%}")
    
    return results


def example_4_custom_dataset():
    """
    Example 4: Using a custom evaluation dataset
    """
    print("\n" + "="*60)
    print("EXAMPLE 4: Custom Dataset Evaluation")
    print("="*60)
    
    # Create custom test cases
    custom_test_cases = [
        {
            "question": "What is the main goal of machine learning?",
            "ground_truth": "The main goal of machine learning is to enable computers to learn from data and improve their performance on tasks without being explicitly programmed.",
            "expected_context": ["machine learning", "learn from data", "improve performance"]
        },
        {
            "question": "What is the difference between AI and machine learning?",
            "ground_truth": "AI is the broader concept of machines being able to carry out tasks in a smart way, while machine learning is a subset of AI that enables systems to learn and improve from experience.",
            "expected_context": ["AI", "machine learning", "subset", "learn from experience"]
        }
    ]
    
    # Save custom dataset
    custom_dataset_path = "evaluation/custom_test.json"
    with open(custom_dataset_path, 'w') as f:
        json.dump({"test_cases": custom_test_cases}, f, indent=2)
    
    print(f"Created custom dataset with {len(custom_test_cases)} test cases")
    
    # Create RAG system
    rag = create_rag_system("data/documents")
    
    # Evaluate with RAGAS
    ragas_evaluator = RAGASEvaluator(rag)
    ragas_results = ragas_evaluator.evaluate(custom_dataset_path)
    
    print(f"\nRAGAS Overall Score: {ragas_results['overall_score']:.3f}")
    
    return ragas_results


def example_5_framework_comparison():
    """
    Example 5: Compare RAGAS and DeepEval results
    """
    print("\n" + "="*60)
    print("EXAMPLE 5: Framework Comparison")
    print("="*60)
    
    # Create RAG system
    rag = create_rag_system("data/documents")
    
    # Run RAGAS evaluation
    print("\nRunning RAGAS evaluation...")
    ragas_evaluator = RAGASEvaluator(rag)
    ragas_results = ragas_evaluator.evaluate(save_results=False)
    
    # Run DeepEval evaluation
    print("\nRunning DeepEval evaluation...")
    deepeval_evaluator = DeepEvalEvaluator(rag)
    deepeval_results = deepeval_evaluator.evaluate(save_results=False)
    
    # Compare results
    print("\nComparing frameworks...")
    comparison = compare_frameworks(ragas_results, deepeval_results)
    
    # Print comparison
    print(f"\nRAGAS Score: {comparison['ragas_score']:.3f}")
    print(f"DeepEval Score: {comparison['deepeval_score']:.3f}")
    print(f"Difference: {comparison['score_difference']:.3f}")
    
    print("\nMetric-wise comparison:")
    for metric, data in comparison['metric_comparison'].items():
        print(f"  {metric}:")
        print(f"    RAGAS: {data['ragas']:.3f}")
        print(f"    DeepEval: {data['deepeval']:.3f}")
        print(f"    Difference: {data['difference']:.3f}")
    
    # Generate visualizations
    print("\nGenerating comparison visualizations...")
    visualize_comparison(comparison)
    
    # Generate report
    print("Generating comparison report...")
    report = generate_report(ragas_results, deepeval_results, comparison)
    
    return comparison


def example_6_batch_evaluation():
    """
    Example 6: Batch evaluation with multiple configurations
    """
    print("\n" + "="*60)
    print("EXAMPLE 6: Batch Evaluation with Different Configurations")
    print("="*60)
    
    # Different RAG configurations to test
    configurations = [
        {"chunk_size": 500, "chunk_overlap": 50, "retriever_k": 3},
        {"chunk_size": 1000, "chunk_overlap": 200, "retriever_k": 4},
        {"chunk_size": 1500, "chunk_overlap": 300, "retriever_k": 5},
    ]
    
    results_comparison = []
    
    for i, config in enumerate(configurations, 1):
        print(f"\nConfiguration {i}: {config}")
        
        # Create RAG system with specific configuration
        rag = RAGSystem(
            chunk_size=config['chunk_size'],
            chunk_overlap=config['chunk_overlap'],
            retriever_k=config['retriever_k']
        )
        
        # Reset and reload documents
        rag.reset_vectorstore()
        rag.initialize_from_documents("data/documents")
        
        # Evaluate with RAGAS
        evaluator = RAGASEvaluator(rag)
        results = evaluator.evaluate(save_results=False)
        
        results_comparison.append({
            'config': config,
            'overall_score': results['overall_score'],
            'metrics': results['metrics']
        })
        
        print(f"  Overall Score: {results['overall_score']:.3f}")
    
    # Find best configuration
    best_config = max(results_comparison, key=lambda x: x['overall_score'])
    print(f"\nBest Configuration: {best_config['config']}")
    print(f"Best Score: {best_config['overall_score']:.3f}")
    
    return results_comparison


def example_7_incremental_evaluation():
    """
    Example 7: Incremental evaluation (add documents and re-evaluate)
    """
    print("\n" + "="*60)
    print("EXAMPLE 7: Incremental Evaluation")
    print("="*60)
    
    # Initial evaluation with base documents
    print("\nInitial evaluation with base documents...")
    rag = create_rag_system("data/documents")
    
    evaluator = RAGASEvaluator(rag)
    initial_results = evaluator.evaluate(save_results=False)
    print(f"Initial Score: {initial_results['overall_score']:.3f}")
    
    # Add more content (simulate adding new documents)
    print("\nAdding additional context...")
    new_content = """
    Advanced Topics in Machine Learning
    
    Neural Architecture Search (NAS) is an automated method for designing neural network architectures.
    It uses machine learning to find optimal network structures for specific tasks.
    
    Transfer Learning allows models trained on one task to be adapted for related tasks.
    This significantly reduces training time and data requirements.
    
    Few-shot Learning enables models to learn from very few examples.
    This is crucial for applications where labeled data is scarce.
    """
    
    # Save new content
    new_doc_path = Path("data/documents/advanced_ml.txt")
    with open(new_doc_path, 'w') as f:
        f.write(new_content)
    
    # Re-initialize RAG system with all documents
    print("Re-indexing with additional documents...")
    rag.reset_vectorstore()
    rag.initialize_from_documents("data/documents")
    
    # Re-evaluate
    print("\nRe-evaluating with enhanced knowledge base...")
    evaluator = RAGASEvaluator(rag)
    enhanced_results = evaluator.evaluate(save_results=False)
    print(f"Enhanced Score: {enhanced_results['overall_score']:.3f}")
    
    # Compare improvement
    improvement = enhanced_results['overall_score'] - initial_results['overall_score']
    print(f"\nImprovement: {improvement:+.3f}")
    
    # Clean up
    new_doc_path.unlink()
    
    return initial_results, enhanced_results


def main():
    """
    Main function to run examples
    """
    print("\n" + "="*80)
    print(" RAG EVALUATION SYSTEM - EXAMPLES ")
    print("="*80)
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n⚠️  Warning: OPENAI_API_KEY not found in environment variables!")
        print("Please set it in your .env file to run the examples.")
        return
    
    # Menu
    print("\nAvailable Examples:")
    print("1. Basic RAG System Usage")
    print("2. RAGAS Evaluation")
    print("3. DeepEval Evaluation")
    print("4. Custom Dataset Evaluation")
    print("5. Framework Comparison (RAGAS vs DeepEval)")
    print("6. Batch Evaluation with Different Configurations")
    print("7. Incremental Evaluation")
    print("8. Run All Examples")
    print("0. Exit")
    
    while True:
        choice = input("\nSelect an example (0-8): ").strip()
        
        if choice == "0":
            print("Exiting...")
            break
        elif choice == "1":
            example_1_basic_rag_usage()
        elif choice == "2":
            example_2_ragas_evaluation()
        elif choice == "3":
            example_3_deepeval_evaluation()
        elif choice == "4":
            example_4_custom_dataset()
        elif choice == "5":
            example_5_framework_comparison()
        elif choice == "6":
            example_6_batch_evaluation()
        elif choice == "7":
            example_7_incremental_evaluation()
        elif choice == "8":
            # Run all examples
            example_1_basic_rag_usage()
            example_2_ragas_evaluation()
            example_3_deepeval_evaluation()
            example_4_custom_dataset()
            example_5_framework_comparison()
            example_6_batch_evaluation()
            example_7_incremental_evaluation()
            print("\n✅ All examples completed!")
            break
        else:
            print("Invalid choice. Please select 0-8.")
            continue
        
        # Ask if user wants to continue
        if choice != "8":
            cont = input("\nRun another example? (y/n): ").strip().lower()
            if cont != 'y':
                break
    
    print("\n" + "="*80)
    print("Thank you for using the RAG Evaluation System!")
    print("="*80)


if __name__ == "__main__":
    main()
