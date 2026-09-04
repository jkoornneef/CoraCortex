import os
import time
from pathlib import Path

def atomic_write_text(file_path: Path, data: str):
    # 1. Write to a sibling temporary file
    # We use the same directory to ensure we stay on the same drive/partition
    temp_path = file_path.with_suffix(f".{os.getpid()}.tmp")
    
    try:
        temp_path.write_text(data, encoding="utf-8")
        
        # 2. Try to replace the target file
        # We wrap this in a tiny retry loop for Windows stability
        retries = 5
        for i in range(retries):
            try:
                # os.replace is the most robust cross-platform way to overwrite
                os.replace(temp_path, file_path)
                break
            except PermissionError:
                if i == retries - 1: # Last attempt
                    raise
                time.sleep(0.01 * (i + 1)) # Back off slightly
    finally:
        # Clean up if something went wrong before the replace
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


