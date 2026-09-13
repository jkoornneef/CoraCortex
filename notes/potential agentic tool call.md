# Potential Agentic Toolset

Good Starting Toolset for Local LLM Assistant

Here's a practical starter set organized by category:

### Core File/System Tools
```{
    "read_file": {
        "description": "Read file contents (text, code, logs)",
        "params": ["file_path", "encoding?"],
        "returns": "file_contents"
    },
    "read_image": {
        "description": "Read image file for vision processing",
        "params": ["file_path"],
        "returns": "image_data_for_vision_model"
    },
    "list_directory": {
        "description": "List files/folders in a directory",
        "params": ["path", "recursive?"],
        "returns": "file_tree"
    },
    "write_file": {
        "description": "Create or overwrite text files",
        "params": ["file_path", "content"],
        "returns": "success/error"
    }
}
```

### Execution Tools
```{
    "run_command": {
        "description": "Execute shell/terminal commands",
        "params": ["command", "timeout?", "cwd?"],
        "returns": "stdout, stderr, exit_code",
        "important": "Cross-platform: use subprocess, handle paths"
    },
    "run_python": {
        "description": "Execute Python code snippets",
        "params": ["code", "timeout?"],
        "returns": "output/error"
    },
    "open_application": {
        "description": "Launch Windows/Mac/Linux apps",
        "params": ["app_name", "args?"],
        "cross_platform": "Use platform detection"
    }
}
```

### Information Tools
```{
    "web_search": {
        "description": "Search the web (you have this)",
        "existing": true
    },
    "query_rag": {
        "description": "Query RAG knowledge base",
        "params": ["query", "num_results?"],
        "returns": "relevant_documents_with_paths"
    },
    "get_file_info": {
        "description": "Get metadata (size, modified, type)",
        "params": ["file_path"],
        "returns": "metadata"
    }
}
```

### Practical Utilities
```{
    "copy_file": {
        "description": "Copy files",
        "cross_platform": true
    },
    "delete_file": {
        "description": "Delete files (with confirmation)",
        "safety": "Ask user first"
    },
    "create_directory": {
        "description": "Create directories",
        "params": ["folder_path"]
    },
    "delete_directory": {
        "description": "Delete directories (with confirmation)",
        "params": ["folder_path", "recursive?", "ensure_empty?"],
        "safety": "Ask user first"
    },
    "get_system_info": {
        "description": "Get OS, Python version, disk space",
        "useful_for": "Troubleshooting, app compatibility"
    }
}
```

### Optional Advanced (Phase 2)
```{
    "screenshot": {
        "description": "Capture screen (help with GUI apps)",
        "optional": true
    },
    "clipboard": {
        "description": "Read/write clipboard",
        "optional": true
    },
    "ahk": {
        "description": "Run AutoHotkey scripts",
        "params": ["script_path", "params?"],
        "optional": true
    },
    "ocr_image": {
        "description": "Extract text from images",
        "optional": true,
        "note": "If you need more than vision model"
    }
}
```

### Implementation Example
```class ToolKit:
    def __init__(self):
        self.tools = {
            "read_file": self.read_file,
            "read_image": self.read_image,
            "run_command": self.run_command,
            "web_search": self.web_search,  # existing
            "query_rag": self.query_rag,     # existing
        }
    
    def run_command(self, command: str, timeout: int = 30):
        """Cross-platform safe execution"""
        import subprocess
        import platform
        
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=os.path.expanduser("~")
            )
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr
            }
        except subprocess.TimeoutExpired:
            return {"error": "Command timeout"}
    
    def read_image(self, file_path: str):
        """For RAG-identified images"""
        from PIL import Image
        return Image.open(file_path)
```

#### Safety Considerations
⚠️ run_command: Log all executions, restrict dangerous commands

✅ read_*: Safe by default

#### Priority Order
##### Start with:
- read_file
- read_image
- run_command
- query_rag (we have due to prompt vs process seperation, but we should allow an agent to call it directly for additional information)
- web_search (we have due to prompt vs process seperation, but we should allow an agent to call it directly for additional information)
