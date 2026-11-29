from pathlib import Path
from setuptools import find_packages, setup


BASE_DIR = Path(__file__).resolve().parent

setup(
    name="kilimoai",
    version="1.0.0",
    description="Crop recommendation system for farm soil and weather data",
    py_modules=["app", "train_model"],
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        "Flask",
        "Flask-SQLAlchemy",
        "Werkzeug",
        "pandas",
        "numpy",
        "scikit-learn",
        "joblib",
    ],
)
