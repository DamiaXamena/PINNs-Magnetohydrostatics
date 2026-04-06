# Solving Magnetohydrostatic Equilibria with PINNs
*Applying Physics-Informed Neural Networks (PINNs) to the 2D Grad-Shafranov Equation.*

### Overview
This repository contains the ongoing development of my final year physics project (TFG) at the University of the Balearic Islands (UIB). The core objective is to bypass traditional, computationally expensive Magnetohydrodynamic (MHD) simulations by directly solving Magnetohydrostatic (MHS) equilibria using Deep Learning (mesh-free approach).

### The Physics Model
The project models complex solar coronal structures by solving the 2D Grad-Shafranov (GS) equation. In this specific approach, the force-free term is omitted, focusing entirely on the pressure gradients. The governing equation for the magnetic flux function $A(x, z)$ is:

$$\nabla^2 A = - \mu_0 \frac{\partial P(A, z)}{\partial A}$$

To accurately represent the solar atmosphere, the pressure model incorporates both a Coronal Hole and a Pressure Plume. These terms are globally modulated by a gravitational stratification factor, heavily dependent on the temperature profile $T(A)$ and the height $z$:

$$P(A, z) = \left( P_{CH}(A) + P_{plume}(A) \right) e^{-\frac{z}{T(A)}}$$

Embedding these non-linear Partial Differential Equations (PDEs) directly into the loss function of a neural network allows us to achieve high-fidelity, real-time evaluations without relying on traditional Finite Element Methods (FEM).

### Methodology & Progression
Built entirely with **PyTorch**, the architecture evaluates network convergence and generalization through escalating physical complexity:
* **Phase 1:** 1D Damped Oscillator & 2D Laplace equation.
* **Phase 2:** 2D GS Equation with stratified pressure (Coronal Hole + Pressure Plume).
* **Phase 3 (Current):** Parametric PINNs (4 to 7 inputs) modeling equilibria under varying structural parameters.

### Results & Validation
* Achieved a Mean Squared Error (MSE) convergence in the order of **1e-8** for basic configurations and **1e-7** for 4-variable parametric models.
* The PINN solutions maintain high physical fidelity when validated against traditional numerical reference models.

*(Please refer to the `results/` folder for visual representations of the loss convergence and 2D magnetic flux contours).*

### Tech Stack & Repository Structure
* **Language:** Python 3.x
* **AI / Deep Learning:** PyTorch
* **Data Processing & Visualization:** NumPy, Pandas, Matplotlib

**Folder Structure:**
* `notebooks/`: Contains the documented Jupyter Notebooks for each phase of the project.
* `results/`: Stores the generated outputs, including weights (`.pth`) and figures (`.png`).

---
*Created by [Damià Xamena Colom] - Physics Undergrad @ UIB | Scientific Machine Learning*
