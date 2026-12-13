"""
Project Environment Setup
Usage:
    python3 setup_project.py

Prepares the project environment and testing tools.
Existing files and databases are preserved.
"""

import os
import sys
import platform
import subprocess
import venv
from pathlib import Path

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent
VENV_DIR = ROOT_DIR / ".venv"
REQUIREMENTS_FILE = ROOT_DIR / "requirements.txt"

REQUIRED_PYTHON = (3, 10)

DIRECTORIES = [
    "benchmarks",
    "database",
    "dataset",
    "dataset/videos",
    "input",
    "models",
    "output",
    "tests",
]

TOTAL_STEPS = 8


# ==========================================
# HELPER FUNCTIONS
# ==========================================


def print_step(number, message):
    print(f"\n[{number}/{TOTAL_STEPS}] {message}")
    print("-" * 60)


def run_command(command):
    subprocess.run(
        [str(item) for item in command],
        cwd=ROOT_DIR,
        check=True,
    )


def get_venv_python():
    if platform.system() == "Windows":
        return VENV_DIR / "Scripts" / "python.exe"

    return VENV_DIR / "bin" / "python"


# ==========================================
# STEP 1: CHECK SYSTEM
# ==========================================


def check_system():
    print_step(1, "Checking system information")

    print(f"Operating System : {platform.system()}")
    print(f"Architecture     : {platform.machine()}")
    print(f"Python Version   : {platform.python_version()}")
    print(f"Project Path     : {ROOT_DIR}")
    print(f"CPU Threads      : {os.cpu_count()}")


# ==========================================
# STEP 2: CHECK PYTHON VERSION
# ==========================================


def check_python():
    print_step(2, "Checking Python version")

    if sys.version_info[:2] != REQUIRED_PYTHON:
        raise RuntimeError("Python 3.10 is required. " "Please run this script using Python 3.10.")

    print("[OK] Compatible Python version detected")


# ==========================================
# STEP 3: CREATE VIRTUAL ENVIRONMENT
# ==========================================


def create_virtual_environment():
    print_step(3, "Preparing virtual environment")

    python_path = get_venv_python()

    if not VENV_DIR.exists():
        print("Creating .venv directory...")

        venv.EnvBuilder(with_pip=True).create(VENV_DIR)

        print("[OK] Virtual environment created")

    elif python_path.is_file():
        print("[OK] Existing virtual environment found")

    else:
        raise RuntimeError(
            "An incomplete virtual environment exists. " "Please inspect the .venv directory."
        )

    version = subprocess.check_output(
        [
            str(python_path),
            "-c",
            "import sys; print('.'.join(map(str, sys.version_info[:2])))",
        ],
        text=True,
    ).strip()

    if version != "3.10":
        raise RuntimeError(
            f"Existing virtual environment uses Python {version}, " "but Python 3.10 is required."
        )

    return python_path


# ==========================================
# STEP 4: CREATE PROJECT DIRECTORIES
# ==========================================


def create_directories():
    print_step(4, "Creating project directories")

    for directory in DIRECTORIES:
        path = ROOT_DIR / directory

        if path.exists():
            print(f"[EXISTS] {directory}/")
        else:
            path.mkdir(parents=True, exist_ok=True)
            print(f"[CREATED] {directory}/")

    print("[OK] Existing project data preserved")


# ==========================================
# STEP 5: VALIDATE REQUIREMENTS FILE
# ==========================================


def validate_requirements():
    print_step(5, "Checking requirements.txt")

    if not REQUIREMENTS_FILE.is_file():
        raise FileNotFoundError("requirements.txt was not found.")

    invalid_lines = []

    shell_commands = (
        "python ",
        "python3 ",
        "python3.10 ",
        "pip ",
        "pip3 ",
        "sudo ",
        "wget ",
        "curl ",
        "ffmpeg ",
        "source ",
        "git ",
    )

    with REQUIREMENTS_FILE.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            line = line.strip()

            if not line or line.startswith("#"):
                continue

            if line.startswith(shell_commands):
                invalid_lines.append((line_number, line))

    if invalid_lines:
        print("[ERROR] Invalid requirements entries:")

        for number, line in invalid_lines:
            print(f"  Line {number}: {line}")

        raise RuntimeError("Remove terminal commands from requirements.txt " "before continuing.")

    print("[OK] Basic requirements format check passed")


# ==========================================
# STEP 6: INSTALL TESTING TOOLS
# ==========================================


def install_testing_tools(python_path):
    print_step(6, "Installing testing tools")

    run_command(
        [
            python_path,
            "-m",
            "pip",
            "install",
            "pytest==9.2.0",
        ]
    )

    print("[OK] Testing tools installed")


# ==========================================
# STEP 7: CHECK DEPENDENCIES
# ==========================================


def check_dependencies(python_path):
    print_step(7, "Checking installed dependencies")

    result = subprocess.run(
        [
            str(python_path),
            "-m",
            "pip",
            "check",
        ],
        cwd=ROOT_DIR,
        check=False,
    )

    if result.returncode == 0:
        print("[OK] No dependency conflicts detected")
        return True

    print("[WARNING] Dependency conflicts detected")
    print("Review the warnings displayed above.")

    return False


# ==========================================
# STEP 8: CHECK PROJECT FILES
# ==========================================


def check_project_files():
    print_step(8, "Checking project files")

    required_files = [
        "main.py",
        "config.yaml",
        "README.md",
        "requirements.txt",
        "src/__init__.py",
        "src/config_loader.py",
        "src/detector.py",
        "src/identity_manager.py",
        "src/tracker.py",
        "src/utils.py",
        "src/video_processor.py",
        "tests/test_utils.py",
    ]

    missing_files = []

    for filename in required_files:

        if (ROOT_DIR / filename).is_file():
            print(f"[OK] {filename}")
        else:
            print(f"[MISSING] {filename}")
            missing_files.append(filename)

    return missing_files


# ==========================================
# SETUP SUMMARY
# ==========================================


def print_summary(dependencies_ok, missing_files):

    print("\n" + "=" * 60)
    print("               SETUP SUMMARY")
    print("=" * 60)

    print("Python version       : OK")
    print("Virtual environment  : OK")
    print("Project directories  : OK")
    print("Requirements format  : Basic check passed")
    print("Testing tools        : OK")

    dependency_status = "OK" if dependencies_ok else "Review required"

    print(f"Dependency check     : {dependency_status}")

    file_status = "OK" if not missing_files else "Missing files"

    print(f"Project files        : {file_status}")

    print("\nExisting project data has been preserved.")

    print(
        "Application dependencies, model assets and datasets "
        "require separate preparation and authorization."
    )

    print("\nActivate your virtual environment:")

    if platform.system() == "Windows":
        print(r".venv\Scripts\activate")
    else:
        print("source .venv/bin/activate")

    print("\nTesting tools:")
    print("python -m pytest tests/ -v")

    print("\n" + "=" * 60)

    if dependencies_ok and not missing_files:
        print("ENVIRONMENT PREPARATION COMPLETED")
    else:
        print("ENVIRONMENT PREPARED WITH WARNINGS")

    print("=" * 60)


# ==========================================
# MAIN ENTRY POINT
# ==========================================


def main():

    print("=" * 60)
    print("          PROJECT ENVIRONMENT SETUP")
    print("=" * 60)

    try:
        check_system()
        check_python()

        python_path = create_virtual_environment()

        create_directories()
        validate_requirements()
        install_testing_tools(python_path)

        dependencies_ok = check_dependencies(python_path)

        missing_files = check_project_files()

        print_summary(
            dependencies_ok,
            missing_files,
        )

        return 0 if (dependencies_ok and not missing_files) else 1

    except subprocess.CalledProcessError as error:
        print(f"\n[ERROR] Command failed: {error}")
        return 1

    except Exception as error:
        print(f"\n[ERROR] Setup failed: {error}")
        return 1

    except KeyboardInterrupt:
        print("\nSetup cancelled by user.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
