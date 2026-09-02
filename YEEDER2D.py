import numpy as np
from scipy.sparse import diags

# INPUT - sizes Nx & Ny of the 2D grid
#       - resolution parameters dx & dy of the 2D grid
# OUTPUT - The DEX, DEY, DHX & DHY operators

# Implement the derivatives as a matrix operator
class YEEDER2D:
    def __init__(self, Nx, Ny, dx, dy, k0):

        # Create the new value M = Nx * Ny
        M = Nx * Ny

        # Begin with the diagonals for the x operators - 
        # the main diagonal and the adjacent one
        self.main_diags = np.ones(M) * (-1)
        self.second_diags_y = np.ones(M - 1)
        self.second_diags_y[(Ny - 1)::Ny] = 0
        
        # Now implement the diagonals for the y operators - 
        # the main diagonal and the one at distance N
        self.second_diags_x = np.ones(M - Ny)

        # Create the required lists and differential operators for Ex
        self.diagonals_e_x = [self.main_diags, self.second_diags_x]
        self.Diff_e_x = diags(self.diagonals_e_x, [0, Ny]) / (k0 * dx)

        # Create the required lists and differential operators for Ey
        self.diagonals_e_y = [self.main_diags, self.second_diags_y]
        self.Diff_e_y = diags(self.diagonals_e_y, [0, 1]) / (k0 * dy)

        # The H operators are the complex conjugates of the E operators
        self.Diff_h_x = -self.Diff_e_x.T
        self.Diff_h_y = -self.Diff_e_y.T
