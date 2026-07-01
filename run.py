import sys
import os
import subprocess
import uvicorn

def print_help():
    print("""
Bankruptcy Prediction Pipeline CLI Orchestrator

Usage:
  python run.py <command>

Commands:
  train        Execute the ML ingestion, training, evaluation and serialization pipeline.
  api          Launch the FastAPI prediction service server (port 8000).
  dashboard    Launch the Streamlit web diagnostics dashboard (port 8501).
  test         Run all unit and integration test suites.
  help         Display this instructions overview.
""")

def run_train():
    print("Executing training pipeline...")
    from src.pipeline import run_training_pipeline
    run_training_pipeline()

def run_api():
    print("Launching FastAPI prediction server...")
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)

def run_dashboard():
    print("Launching Streamlit dashboard...")
    # Invoke streamlit CLI directly as subprocess
    subprocess.run(["streamlit", "run", "app/dashboard.py", "--server.port", "8501"])

def run_tests():
    print("Executing testing suite...")
    subprocess.run(["python", "-m", "unittest", "discover", "-s", "tests"])

def main():
    if len(sys.argv) < 2:
        print_help()
        sys.exit(1)
        
    cmd = sys.argv[1].lower()
    
    if cmd == "train":
        run_train()
    elif cmd == "api":
        run_api()
    elif cmd == "dashboard":
        run_dashboard()
    elif cmd == "test":
        run_tests()
    elif cmd in ("help", "--help", "-h"):
        print_help()
    else:
        print(f"Unknown command: {cmd}")
        print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()
