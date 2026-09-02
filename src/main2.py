# src/main.py
import sys
import json
from src.core.manager import RescanEngine

def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py [rescan|chat] <plugin_id>")
        return

    command = sys.argv[1]

    if command == "rescan":
        source_id = sys.argv[2]
        with open('plugins.json') as f:
            config = json.load(f)
        
        source_cfg = config['data_sources'].get(source_id)
        if not source_cfg:
            print(f"Source {source_id} not found in plugins.json")
            return

        engine = RescanEngine()
        engine.run_rescan(source_id, source_cfg)

    elif command == "chat":
        # Chat loop starts here
        pass

if __name__ == "__main__":
    main()


    