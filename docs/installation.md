This document describes possible ways to get pyhabitats library. It assumes you are familiar with using a terminal.

# 1. uv installation
1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) package manager.
2. Create a project.
```bash
uv init habitat-analysis --bare
cd habitat-analysis
```
3. Add pyhabitats to the project's dependencies.
```bash
uv add pyhabitats
```
This command will create virtual environment `.venv` for your project and add pyhabitats to dependencies section in `pyproject.toml` file.

# 2. pip installation
1. Ensure you have [Python 3.11](https://www.python.org/downloads/) installed.
```bash
python3 --version
```
2. Create a project.
```bash
mkdir habitat-analysis
cd habitat-analysis
```
3. Create virtual environment and activate it.
```bash
python3 -m venv .venv
source .venv/bin/activate
```
4. Install pyhabitats from PyPI.
```bash
pip install pyhabitats
```

## Troubleshooting
If the installation fails create an [issue](https://github.com/vecel/pyhabitats/issues) with details and steps to reproduce the problem in pyhabitats GitHub repository.