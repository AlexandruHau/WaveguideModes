import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.sparse import diags, bmat
from scipy.sparse.linalg import eigs
from scipy import sparse

# Use the two previous programs standing for the 
# waveguide design and the differential operators
# to calculate the modes
from WAVEGUIDE import Waveguide
from YEEDER2D import YEEDER2D

# Create a waveguide object for the start and extract the differential
# operators from the Nx and Ny coordinates and add the k0 normalization
waveguide = Waveguide()
k0 = 2 * np.pi / waveguide.lambda_zero
yeeder2D = YEEDER2D(waveguide.Nx, waveguide.Ny, waveguide.dx, waveguide.dy, k0)

# Interchange variables
DEX, DEY, DHX, DHY = yeeder2D.Diff_e_x, yeeder2D.Diff_e_y, yeeder2D.Diff_h_x, yeeder2D.Diff_h_y
ERXX, URXX, ERYY, URYY, ERZZ, URZZ = waveguide.ERxx, waveguide.URxx, waveguide.ERyy, waveguide.URyy, waveguide.ERzz, waveguide.URzz

# Transform all of the ER and UR (95 x 98 matrices) into (9130 x 9130) matrices
# IMPORTANT: Use the sparse matrix representation instead of the dense numpy representation
# to avoid crushing the PC
ERXX = diags(ERXX.ravel(order = 'F'), 0) 
ERYY = diags(ERYY.ravel(order = 'F'), 0) 
ERZZ = diags(ERZZ.ravel(order = 'F'), 0) 
URXX = diags(URXX.ravel(order = 'F'), 0) 
URYY = diags(URYY.ravel(order = 'F'), 0) 
URZZ = diags(URZZ.ravel(order = 'F'), 0) 

# Inverse of the ERZZ and URzz tensors
inv_ERzz = diags(1.0 / ERZZ.diagonal(), 0) 
inv_URzz = diags(1.0 / URZZ.diagonal(), 0)

# Number of grid points
M = waveguide.Nx * waveguide.Ny

print(ERZZ.shape)
print(DEX.shape)
print(DEY.shape)

# Eigenvlaue equation for the modes - create the PQ matrices
# P matrix elements - each of them an M x M matrix and using
# element-wise multiplication, NOT matrix multiplication
P11 = DEX @ inv_ERzz @ DHY
P12 = -(DEX @ inv_ERzz @ DHX + URYY)
P21 = DEY @ inv_ERzz @ DHY + URXX
P22 = -DEY @ inv_ERzz @ DHX

# Q matrix elements
Q11 = DHX @ inv_URzz @ DEY
Q12 = -(DHX @ inv_URzz @ DEX + ERYY)
Q21 = DHY @ inv_URzz @ DEY + ERXX
Q22 = -DHY @ inv_URzz @ DEX

# Merge the elements into 2M x 2M matrices
P = bmat([[P11, P12], [P21, P22]])
Q = bmat([[Q11, Q12], [Q21, Q22]])

PQ = P @ Q
print("Start the eigenvalue equation:\n")

# Work now on the eigenvalue equation
eigvals, eigvecs = eigs(PQ, k=8, sigma = (-1) * waveguide.rib_n2**2, which = 'LM')

np.savez("Eigenmodes.npz", eigenvalues=eigvals, eigenvectors=eigvecs)
