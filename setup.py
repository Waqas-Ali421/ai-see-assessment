"""
Setup script for AI.SEE Assessment Environment
==============================================

This script sets up the Python environment and installs all required dependencies
for the YOLO model inference and ONNX conversion assessment.

Usage:
    python setup.py
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed:")
        print(f"Error: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    print("🔍 Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} is compatible")
        return True
    else:
        print(f"✗ Python {version.major}.{version.minor}.{version.micro} is not compatible")
        print("Please use Python 3.8 or higher")
        return False

def setup_environment():
    """Set up the complete environment"""
    print("AI.SEE Assessment - Environment Setup")
    print("=" * 40)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Check if requirements.txt exists
    if not Path("requirements.txt").exists():
        print("✗ requirements.txt not found!")
        return False
    
    # Install requirements
    if not run_command("pip install -r requirements.txt", "Installing Python packages"):
        return False
    
    # Verify key installations
    verification_commands = [
        ("python -c \"import torch; print(f'PyTorch: {torch.__version__}')\"", "Verifying PyTorch"),
        ("python -c \"import onnx; print(f'ONNX: {onnx.__version__}')\"", "Verifying ONNX"),
        ("python -c \"import onnxruntime; print(f'ONNX Runtime: {onnxruntime.__version__}')\"", "Verifying ONNX Runtime"),
        ("python -c \"import ultralytics; print(f'Ultralytics: {ultralytics.__version__}')\"", "Verifying Ultralytics"),
    ]
    
    for command, description in verification_commands:
        if not run_command(command, description):
            return False
    
    # Check for required files
    required_files = ["yolo11n.pt", "image-2.png"]
    for file in required_files:
        if Path(file).exists():
            print(f"✓ Found required file: {file}")
        else:
            print(f"✗ Missing required file: {file}")
            return False
    
    print("\n" + "=" * 40)
    print("✅ Environment setup completed successfully!")
    print("\nYou can now run the assessment with:")
    print("python ai_see_assessment.py")
    print("=" * 40)
    
    return True

if __name__ == "__main__":
    success = setup_environment()
    if not success:
        sys.exit(1)
