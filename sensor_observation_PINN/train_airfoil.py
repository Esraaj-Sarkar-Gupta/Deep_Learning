#!/usr/bin/env python3
"""Train the sensor-observation encoder PINN on moving-airfoil flow."""
from trainer import run

if __name__ == "__main__":
    run("airfoil")
