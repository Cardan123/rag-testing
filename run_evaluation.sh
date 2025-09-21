#!/bin/bash

# RAG Evaluation System - Quick Start Script
# This script helps you quickly run different evaluation scenarios

echo "================================================"
echo "     RAG EVALUATION SYSTEM - QUICK START       "
echo "================================================"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies if needed
echo "Checking dependencies..."
pip install -q -r requirements.txt

# Check for .env file
if [ ! -f ".env" ]; then
    echo ""
    echo "⚠️  Warning: .env file not found!"
    echo "Creating .env from template..."
    cp .env.example .env
    echo "Please edit .env and add your OPENAI_API_KEY"
    echo ""
    read -p "Press Enter after adding your API key..."
fi

# Menu
echo ""
echo "Select an evaluation option:"
echo "1) Run complete evaluation (RAGAS + DeepEval)"
echo "2) Run RAGAS evaluation only"
echo "3) Run DeepEval evaluation only"
echo "4) Run interactive examples"
echo "5) Reset vector database and re-index"
echo "6) Generate comparison from existing results"
echo "0) Exit"
echo ""

read -p "Enter your choice (0-6): " choice

case $choice in
    1)
        echo "Running complete evaluation..."
        python main.py --mode both
        ;;
    2)
        echo "Running RAGAS evaluation..."
        python main.py --mode ragas
        ;;
    3)
        echo "Running DeepEval evaluation..."
        python main.py --mode deepeval
        ;;
    4)
        echo "Running interactive examples..."
        python example_usage.py
        ;;
    5)
        echo "Resetting vector database..."
        rm -rf chroma_db/
        echo "Re-indexing documents..."
        python main.py --mode both --reset
        ;;
    6)
        echo "Available result files:"
        ls -la results/*.json 2>/dev/null || echo "No results found"
        echo ""
        read -p "Enter RAGAS results filename: " ragas_file
        read -p "Enter DeepEval results filename: " deepeval_file
        python main.py --mode compare --ragas-results "results/$ragas_file" --deepeval-results "results/$deepeval_file"
        ;;
    0)
        echo "Exiting..."
        exit 0
        ;;
    *)
        echo "Invalid choice. Exiting..."
        exit 1
        ;;
esac

echo ""
echo "================================================"
echo "           Evaluation Complete!                 "
echo "================================================"
echo ""
echo "Check the 'results' folder for detailed outputs:"
echo "- JSON files with metrics"
echo "- CSV files for spreadsheet analysis"
echo "- PNG/HTML files for visualizations"
echo "- Markdown reports"
echo ""
