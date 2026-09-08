def print_startup_banner():
    AMBER = "\033[38;5;208m"
    GREEN = "\033[92m"
    DIM = "\033[2m"
    BOLD = "\033[1m"
    RESET = "\033[0m"

    banner = rf"""{GREEN}{BOLD}
  ___   ___   ___  ___        ___  ___   ___  ___   ___
 |     |   | |__/ |___|      |    |   | |__/   |   |___  \ /  
 |___  |___| |  \ |   |      |___ |___| |  \   |   |___  / \  {RESET}
    """
    print(banner)
    print(rf"""{GREEN}{DIM} > CORA_CORTEX_SYS_INIT: OK""")
    print(rf""" > NEURAL_PATHWAYS: LOADED{RESET}""")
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