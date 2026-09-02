import numpy as np
import matplotlib.pyplot as plt
import math
import yaml

# Waveguide design
class Waveguide:
    def __init__(self):

        # Start with the refractive indices
        self.rib_n1 = 1
        self.rib_n2 = 3.5
        self.rib_n3 = 1.5

        # Add the dimensions
        self.rib_w = 0.8
        self.rib_h = 0.6
        self.rib_t = 0.6 

        # Add a spacer array for the spacings between the 
        # simulation boundaries and waveguide edges
        self.spacer = np.array([1.7, 1.5, 1.5, 1.5])

        # Add the desired wavelength, the number of points
        # for sampling the shortest wavelength and the maximum n
        self.lambda_zero = 1.55
        self.n_res = 50
        self.n_max = np.max([self.rib_n1, self.rib_n2, self.rib_n3])

        # First guess for the grid resolution - the matching with the waveguide
        # is still imperfecet (i.e. fraction of a cell filled in)
        self.dx = self.dy = self.lambda_zero / (self.n_max * self.n_res)

        # Now take into account the waveguide dimensions
        self.nx = math.ceil(self.rib_w / self.dx)
        self.dx = self.rib_w / self.nx

        self.ny = math.ceil(self.rib_t / self.dy)
        self.dy = self.rib_t / self.ny

        # Grid size - for the horizontal axis add the two spacings and
        # the width of the waveguide
        self.Sx = self.spacer[0] + self.rib_w + self.spacer[1]
        self.Nx = math.ceil(self.Sx / self.dx)
        self.Sx = self.Nx * self.dx 

        # Grid size - for the vertical axis add the two spacings and
        # the h & t dimensions of the waveguide
        self.Sy = self.spacer[2] + self.rib_h + self.rib_t + self.spacer[3]
        self.Ny = math.ceil(self.Sy / self.dy)
        self.Sy = self.Ny * self.dy 

        # Consider the 2D staggered grid, hence use the 2x resolution
        self.Nx2 = 2 * self.Nx
        self.dx2 = 0.5 * self.dx
        self.Ny2 = 2 * self.Ny
        self.dy2 = 0.5 * self.dy  

        # Initialize the device to air
        self.ER2 = self.rib_n1**2 * np.ones((self.Ny2, self.Nx2))
        self.UR2 = np.ones((self.Ny2, self.Nx2))

        # Calculate the position indices
        # nx1 - distance between the left boundary and left edge of waveguide.
        # nx2 - distance between the right boundary and right edge of waveguide
        self.nx1 = 1 + round(self.spacer[0] / self.dx2)
        self.nx2 = self.nx1 + round(self.rib_w / self.dx2) - 1 

        # y1 - top distance between the top boundary & top side of waveguide
        # (y2 - y1) = h distance
        # (y4 - y3) = t distance
        self.ny1 = 1 + round(self.spacer[2] / self.dy2)
        self.ny2 = self.ny1 + round(self.rib_h / self.dy2) - 1
        self.ny3 = self.ny2 + 1
        self.ny4 = self.ny3 + round(self.rib_t / self.dy2) - 1 
        self.ny5 = self.ny4 + 1

        # Update the waveguide materials now with the other two refractive indices
        self.ER2[int(self.ny1) : int(self.ny2), int(self.nx1) : int(self.nx2)] = self.rib_n2**2
        self.ER2[int(self.ny3 - 1) : int(self.ny4), :] = self.rib_n2**2
        self.ER2[int(self.ny5 - 1) : int(self.Ny2), :] = self.rib_n3**2

        # Extract now the material tensors - see the UPML2D design
        self.ERxx = self.ER2[1:int(self.Ny2):2, 0:int(self.Nx2):2]
        self.ERyy = self.ER2[0:int(self.Ny2):2, 1:int(self.Nx2):2]
        self.ERzz = self.ER2[0:int(self.Ny2):2, 0:int(self.Nx2):2]

        self.URxx = self.UR2[0:self.Ny2:2, 1:self.Nx2:2]
        self.URyy = self.UR2[1:self.Ny2:2, 0:self.Nx2:2]
        self.URzz = self.UR2[1:self.Ny2:2, 1:self.Nx2:2]

waveguide = Waveguide()
print(waveguide.ERzz.shape)
plt.imshow(np.sqrt(waveguide.ERzz), extent = [0, waveguide.Sx, waveguide.Sy, 0])
plt.title("Waveguide design")
plt.colorbar()
plt.show()
