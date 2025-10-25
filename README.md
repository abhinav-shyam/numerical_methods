# Numerical Methods Project

A comprehensive implementation of numerical methods for linear algebra operations and ordinary differential equations (ODEs) using Python and Streamlit.

## Overview

This project consists of two main parts:
1. **Matrix Operations & Eigenvalue Analysis** - Implementation of LU decomposition, eigenvalue computation, and system solving
2. **ODE Solutions** - Multiple numerical methods for solving boundary value problems (BVPs)

## Features

### Part 1: Matrix Analysis (`eigen_lud.py`)

- **LU Decomposition**: Custom implementation with and without partial pivoting
- **Eigenvalue Computation**: Iterative LU decomposition method and Power iteration method
- **Matrix Properties**:
  - Determinant calculation
  - Condition number analysis
  - Comparison with Hilbert matrices
- **Characteristic Polynomial**: Generation of polynomial equations from eigenvalues
- **Matrix Inversion**: Gauss-Jordan elimination method
- **Linear System Solver**: Solve Ax=b using LU decomposition with partial pivoting

### Part 2: ODE Solutions (`solve_ode.py`)

Solves the second-order ODE: d²u/dy² = -P with boundary conditions u(0)=0, u(1)=1

**Methods Implemented**:
- **Analytical Solution**: Exact solution for comparison
- **Shooting Method** with:
  - Explicit Euler integration
  - Implicit Euler integration
  - Bisection method for initial condition optimization
- **Finite Difference Method**: Direct BVP solution using discretization

## Requirements

```
numpy
pandas
scipy
matplotlib
sympy
streamlit
openpyxl  # For Excel file reading
```

## Installation

```bash
pip install numpy pandas scipy matplotlib sympy streamlit openpyxl
```

## Usage

### Running Part 1 (Matrix Analysis)

```bash
streamlit run eigen_lud.py
```

**Note**: Update the Excel file path in the code:
```python
df = pd.read_excel("path/to/your/matrices.xlsx", header=None)
```

The Excel file should contain:
- Columns 0-4: 5×5 matrix A
- Column 5: Vector b1
- Column 6: Vector b2

### Running Part 2 (ODE Solutions)

```bash
streamlit run solve_ode.py
```

Use the interactive slider to switch between different solution methods and visualize results.

## Project Structure

```
.
├── eigen_lud.py          # Part 1: Matrix operations and eigenvalue analysis
├── solve_ode.py          # Part 2: ODE solutions using various methods
└── README.md             # This file
```

## Key Algorithms

### LU Decomposition
- Handles zero diagonal elements automatically
- Implements partial pivoting for numerical stability
- Returns permutation matrix P, lower triangular L, and upper triangular U

### Eigenvalue Methods
- **Iterative LU**: Converges to eigenvalues through repeated LU decomposition
- **Power Method**: Finds dominant eigenvalue through iteration

### ODE Solvers
- **Shooting Method**: Converts BVP to IVP and finds optimal initial conditions
- **Finite Differences**: Direct discretization approach for second-order BVPs

## Interactive Features

### Part 1 Sidebar Options:
- (a) Eigenvalue computation comparison
- (b) Determinant and system uniqueness
- (c) Condition number analysis
- (d) Characteristic polynomial display
- (e) Power method results and matrix inverse
- (f) Solutions for different b vectors

### Part 2 Visualization:
- Select slider to compare different solution methods
- Plots for various P values: -4, 0, 2, 5, 10

## Mathematical Background

### Matrix Analysis
- **Condition Number**: Measures numerical stability (lower is better)
- **Determinant**: Non-zero determinant indicates unique solution
- **Eigenvalues**: Characteristic values that define matrix behavior

### ODE Methods
- **Explicit Euler**: Forward difference approximation (conditionally stable)
- **Implicit Euler**: Backward difference approximation (unconditionally stable)
- **Finite Differences**: Central difference scheme for second derivatives

## Validation

All numerical methods are validated against:
- NumPy's built-in functions (eigenvalues, matrix operations)
- Analytical solutions (for ODE problems)
- Results are displayed with comparison metrics

## Performance Notes

- Default iterations: 10,000 for eigenvalue computation
- Convergence tolerance: 1e-8 to 1e-9
- Grid points for ODE: 100 (adjustable via N parameter)

## Authors

Developed as part of a Numerical Methods course assignment at IIT Hyderabad.