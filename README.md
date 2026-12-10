# meta-state-space-mpc
Implementation of the stochastic model-predictive control approach based on the [meta-state-space representation](https://www.sciencedirect.com/science/article/pii/S0005109824002814). Contains the code and example scripts for the paper titled *Efficient stochastic model-predictive control based on the meta-state-space representation*. The paper is available on [arXiv](https://arxiv.org/abs/2605.26626).


## Installation
**1. Clone the repository**
```bash
git clone https://github.com/AIMotionLab-SZTAKI/meta-state-space-mpc.git
cd meta-state-space-mpc
```
**2. Create virtual environment (recommended)**
```bash
python3 -m venv venv
source venv/bin/activate
```
**3. Install package and dependencies**
```bash
pip install -e .
```

## Examples
The example cases can be found in the `scripts` folder:
- **Case 1** (`mpc_constant_pdf_ref.py`): The control objective is to steer the system to an equilibrium point that corresponds to a selected *probability density function* (PDF). In this example, we apply a bimodal PDF reference.
- **Case 2** (`mpc_constant_mean_ref.py`): The control objective is to steer the system to an equilibrium point that corresponds to an output PDF with a given mean. In this example, we have specified 2 alternate references. If the first reference is infeasible at time index 0, then the second reference is used throughout the simulation.
- **Case 3** (`mpc_tracking_pdf.py`): In this example, we have provided two arbitrary PDFs as reference. After time index 500, we abruptly switch the control objective from the first PDF to the second.
- **Case 3** (`mpc_tracking_mean.py`): Here, we only consider the mean-matching task, but we sequentially increase the reference every 200 time indices. The last reference is at the boundary of the chance constraints, hence the controller steers the system as close to the limit as possible (by obeying the constraints).

To try any of these examples, simply navigate to the project folder and run the corresponding python script. For example:
```bash
cd meta-state-space-mpc
python3 scripts/mpc_tracking_pdf_ref.py
```

## License
This project is licensed under the BSD 3-Clause, see the [LICENSE](LICENSE) file in this repository.

## Citation
If you use this repository in your research, please cite:
```bibtex
@article{gyorok_efficient_2026,
  title={Efficient stochastic model-predictive control based on the meta-state-space representation},
  author={Györök, Bendegúz and Tóth, Roland and Schoukens, Maarten and Péni, Tamás},
  journal={arXiv preprint arXiv:2605.26626},
  year={2026}
}
```

## Funding
This project has been supported by the Air Force Office of Scientific Research under award number FA8655-23-1-7061 and by The MathWorks Inc.

## Acknowledgments
We thank Gerben Beintema for his initial ideas that contributed to this paper. We also thank Kristóf Floch for helping with the GP-MPC implementations.

## Contact
For questions or collaboration:
- Open an issue
- Contact the maintainers via GitHub
- Contact the corresponding author: [gyorokbende@sztaki.hu](mailto:gyorokbende@sztaki.hu)
