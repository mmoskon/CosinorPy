from pathlib import Path
from setuptools import setup

setup(
  name = 'CosinorPy',
  packages = ['CosinorPy'],
  version = '3.2',
  license = 'MIT',
  description = 'Python package for cosinor based rhythmometry',
  long_description = Path(__file__).with_name('README.md').read_text(encoding='utf-8'),
  long_description_content_type = 'text/markdown',
  author = 'Miha Moskon',
  author_email = 'miha.moskon@fri.uni-lj.si',
  url = 'https://github.com/mmoskon/CosinorPy',
  download_url = 'https://github.com/mmoskon/CosinorPy/archive/v3.2.tar.gz',
  keywords = ['cosinor', 'rhythmometry', 'regression', 'bioinformatics'],
  install_requires = [
          'pandas',
          'numpy',
          'matplotlib',
          'seaborn',
          'statsmodels',
          'scipy',
          'openpyxl',
          'scikit-optimize',
      ],
  classifiers = [
    'Development Status :: 3 - Alpha',
    'Intended Audience :: Developers',
    'Topic :: Software Development :: Build Tools',
    'Programming Language :: Python :: 3',
  ],
)