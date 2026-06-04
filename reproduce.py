import os
import sys
from dotenv import load_dotenv
from google import genai
from scraper import run_scraper
from index import PaperIndex
from agent import DeepResearchAgent
from evaluate import run_evaluation

def main():
    print("==================================================")
    print("STARTING AGENTIC DEEP RESEARCH REPRODUCTION SUITE")
    print("==================================================")
    
    # 1. Load API Key
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    
    client = None
    if api_key:
        print("Gemini API key found. Initializing Gemini client...")
        try:
            client = genai.Client(api_key=api_key)
        except Exception as e:
            print(f"Error initializing client: {e}. Running in local/mock mode.")
    else:
        print("No GEMINI_API_KEY found in environment or .env file.")
        print("Running in local/mock fallback mode (no cost, zero API calls).")
        
    # 2. Run Scraper to collect corpus (roughly 400-700 papers from arXiv feed)
    print("\n[Step 1] Running Scraper...")
    # Limit PDF downloads to 5 to run extremely fast and save bandwidth, using abstracts for others
    run_scraper(limit_pdfs=5)
    
    # 3. Build Retrieval Index (Lexical & Semantic)
    print("\n[Step 2] Building Retrieval Index...")
    index = PaperIndex(gemini_client=client)
    if not index.build_index("corpus.json"):
        print("Failed to build retrieval index. Exiting.")
        sys.exit(1)
        
    # 4. Initialize Research Agent
    print("\n[Step 3] Initializing Deep Research Agent...")
    agent = DeepResearchAgent(index, gemini_client=client)
    
    # 5. Run Evaluation Suite over all configurations
    print("\n[Step 4] Running Evaluations & Ablations...")
    # For speed of the reproduction script, we can run on 5 questions by default, 
    # but allow running the full 30 questions. Let's run on 5 by default so it's super fast,
    # and print instructions on how to run the full set.
    max_q = 5
    if len(sys.argv) > 1 and sys.argv[1] == "--full":
        max_q = 30
        print("Running full evaluation suite on all 30 questions.")
    else:
        print(f"Running evaluation on a subset of {max_q} questions for speed.")
        print("To run the full 30-question evaluation, run: python reproduce.py --full")
        
    df = run_evaluation(agent, client=client, max_questions=max_q)
    
    # Save ablation table to CSV
    df.to_csv("ablation_results.csv", index=False)
    print("\nAblation results saved to ablation_results.csv.")
    
    print("\n==================================================")
    print("REPRODUCTION COMPLETED SUCCESSFULLY!")
    print("Predictions logged in: predictions/")
    print("==================================================")

if __name__ == "__main__":
    main()
