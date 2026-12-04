Environment Setup

The Conda environment files provided in this directory can be used to create the virtual environments required to run the code in this repository.

Creating the Environments

Run the following commands to create the corresponding Conda environments:

For general code execution:

conda env create -f environment-py311.yml

For docking code using AutoDock Vina:

conda env create -f environment-vina.yml

Which Environment to Use

py3.11: Use this environment to run all code except for the docking code that uses AutoDock Vina.

vina: Use this environment to run the docking code using AutoDock Vina.

Activate the appropriate environment before running the code:

conda activate py3.11

or

conda activate vina
