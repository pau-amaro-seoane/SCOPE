#!/bin/bash

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install core packages first with version detection
PYVER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"

if [[ $PYVER == "3.12" ]]; then
    pip install --pre numpy scikit-learn matplotlib
else
    pip install numpy scikit-learn matplotlib
fi

# Install remaining requirements
pip install -r requirements.txt

echo "Environment ready. Activate with: source .venv/bin/activate"
