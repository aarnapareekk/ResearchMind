import os

IGNORE = {
    "venv", "venv312", "ragenv", "__pycache__", 
    ".git", "node_modules", ".vscode", ".idea",
    ".pytest_cache", "*.pyc"
}

def print_tree(path, prefix="", max_depth=5, current_depth=0):
    if current_depth >= max_depth:
        return
    
    try:
        items = sorted(os.listdir(path))
    except (PermissionError, FileNotFoundError):
        return

    items = [
        item for item in items
        if item not in IGNORE 
        and not item.startswith('.')
    ]

    for i, item in enumerate(items):
        full_path = os.path.join(path, item)
        is_last = i == len(items) - 1

        print(prefix + ("└── " if is_last else "├── ") + item)

        if os.path.isdir(full_path):
            print_tree(
                full_path,
                prefix + ("    " if is_last else "│   "),
                max_depth,
                current_depth + 1
            )

print(f"\n{os.path.basename(os.getcwd())}/")
print_tree(".")