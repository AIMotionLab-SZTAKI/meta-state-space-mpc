from setuptools import setup, find_namespace_packages

with open('requirements.txt') as f:
    install_requires = [line for line in f]

packages = [a for a in find_namespace_packages(where='.') if a[:7]=='mss_mpc']

setup(name = 'mss_mpc',
      version = '0.0.1',
      description = 'Meta-state-space-based (stochastic) model predictive control toolbox.',
      author = 'Bendeguz M. Gyorok',
      author_email = 'gyorokbende@sztaki.hu',
      python_requires = '>=3.12',
      packages=packages,
      install_requires = install_requires,
    )