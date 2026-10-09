def print_startup_banner():
    AMBER = "\033[38;5;208m"
    GREEN = "\033[92m"
    DIM = "\033[2m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

    # Load version from app.yaml
    version = "unknown"
    try:
        import yaml
        from pathlib import Path
        config_path = Path(__file__).resolve().parent.parent / "config" / "app.yaml"
        if config_path.exists():
            # encoding pinned: the OS default (cp1252 on Windows) raises
            # UnicodeDecodeError on any non-ASCII character in the config.
            with open(config_path, encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            version = cfg.get("app", {}).get("version", "unknown")
    except Exception:
        pass

    banner = rf"""{GREEN}{BOLD}
  ___   ___   ___  ___        ___  ___   ___  ___   ___
 |     |   | |__/ |___|      |    |   | |__/   |   |___  \ /  
 |___  |___| |  \ |   |      |___ |___| |  \   |   |___  / \  {RESET}
    """
    print(banner)
    print(f"{GREEN}{DIM} > CORA_CORTEX_SYS_INIT: OK")
    print(f" > NEURAL_PATHWAYS: LOADED{RESET}")
    print(f"{DIM} > Version: {version}{RESET}")
    print(f"{AMBER}{DIM} Warning: LLMs may lie or hallucinate. Verify all outputs independently.{RESET}")
    print("\n")


def print_shutdown_banner():
    AMBER = "\033[38;5;208m"
    GREEN = "\033[92m"
    DIM = "\033[2m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

    banner = rf"""{AMBER}
  ___   ___   ___  ___        ___  ___   ___  ___   ___
 |     |   | |__/ |___|      |    |   | |__/   |   |___  \ /  
 |___  |___| |  \ |   |      |___ |___| |  \   |   |___  / \  {RESET}
    """
    print(banner)
    print(rf"""{AMBER}{DIM} > CORA_CORTEX_SYS_SHUTDOWN: OK{RESET}""")
    print("\n")