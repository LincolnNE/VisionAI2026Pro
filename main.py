#!/usr/bin/env python3
"""
VisionAI Pro Image Classification System - Main Entry Point
"""

import os
import sys
import argparse
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Add src directory to Python path for Windows compatibility
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

from config.config import current_config

def run_zero_shot_server():
    """Run Zero-shot classification server"""
    import uvicorn
    import socket
    
    print("🚀 Starting Zero-shot Classification Server...")
    
    # Try to find an available port starting from 9002
    port = 9002
    max_attempts = 10
    
    for attempt in range(max_attempts):
        try:
            # Test if port is available
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('', port))
            break
        except OSError:
            port += 1
            if attempt == max_attempts - 1:
                print(f"❌ Could not find available port after {max_attempts} attempts")
                return
    
    print(f"📡 Server will run on http://{current_config.HOST}:{port}")
    print(f"📱 Web interface: http://{current_config.HOST}:{port}/web_apps/zero_shot/zero_shot_web_app.html")
    
    # Run uvicorn directly with the module path
    uvicorn.run(
        "src.api.zero_shot_main:app",
        host=current_config.HOST,
        port=port,
        log_level=current_config.LOG_LEVEL.lower()
    )

def run_advanced_server():
    """Run Advanced classification server"""
    import uvicorn
    
    print("🚀 Starting Advanced Classification Server...")
    print(f"📡 Server will run on http://{current_config.HOST}:8001")
    print(f"📱 Web interface: http://{current_config.HOST}:8001/web_apps/advanced/advanced_web_app.html")
    
    # Run uvicorn directly with the module path
    uvicorn.run(
        "src.api.advanced_main:app",
        host=current_config.HOST,
        port=8001,
        log_level=current_config.LOG_LEVEL.lower()
    )

def run_firebase_server():
    """Run Firebase-based server"""
    import uvicorn
    
    print("🚀 Starting Firebase Server...")
    print(f"📡 Server will run on http://{current_config.HOST}:8003")
    
    # Run uvicorn directly with the module path
    uvicorn.run(
        "src.api.firebase_main:app",
        host=current_config.HOST,
        port=8003,
        log_level=current_config.LOG_LEVEL.lower()
    )

def run_main_server():
    """Run main classification server"""
    import uvicorn
    
    print("🚀 Starting Main Classification Server...")
    print(f"📡 Server will run on http://{current_config.HOST}:{current_config.PORT}")
    print(f"📱 Web interface: http://{current_config.HOST}:{current_config.PORT}")
    
    # Run uvicorn directly with the module path
    uvicorn.run(
        "src.api.main:app",
        host=current_config.HOST,
        port=current_config.PORT,
        log_level=current_config.LOG_LEVEL.lower()
    )

def main():
    parser = argparse.ArgumentParser(description="VisionAI Pro Image Classification System")
    parser.add_argument(
        "server",
        choices=["zero-shot", "advanced", "firebase", "main"],
        help="Which server to run"
    )
    
    args = parser.parse_args()
    
    print("🧠 VisionAI Pro Image Classification System")
    print("=" * 50)
    
    if args.server == "zero-shot":
        run_zero_shot_server()
    elif args.server == "advanced":
        run_advanced_server()
    elif args.server == "firebase":
        run_firebase_server()
    elif args.server == "main":
        run_main_server()

if __name__ == "__main__":
    main()
