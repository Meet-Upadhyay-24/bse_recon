import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
# import matplotlib; matplotlib.use('Qt5Agg')
import scipy
import pickle
sys.path.append(r'D:\Users\Meet\Documents\PycharmProjects\BSD\NCSU scans\Studying on applying Gaussian blur\correctheight')
from compare_methods_cleaner import *
from skimage.filters import unsharp_mask as sharpen
from astropy.units.quantity_helper.function_helpers import block
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from tkinter import filedialog
import tkinter as tk
# Script to reconstruct the surface profile from the surface gradient
# Load the file WD7_4QBSE_plate.pkl from the TESCAN images folder
#with open(r'C:\Users\Meet Upadhyay\PycharmProjects\BSD\NCSU scans\calibration_piece_images\freemelt_plate.pkl', 'rb') as f:
# pick pickle file from folder

# define a function to use sylevester equation to solve for Z_calc
def sylvester_reconstruction(data, dirichlet=False, tikhonov=False):
    # grid spacing
    Nx = data.num_nodes_x
    Ny = data.num_nodes_y
    dx = data.spacing_x
    dy = data.spacing_y
    x, y = data.x_grid, data.y_grid
    # Z_hat_x = -data.Mx
    # Z_hat_y = -data.My
    Z_hat_x = data.nsx
    Z_hat_y = data.nsy
    # Z_hat_x = data.gradient_x
    # Z_hat_y = data.gradient_y
    z = data.heights
    # z = scipy.ndimage.gaussian_filter(z, sigma=6)
    # rotation matrix
    # rot_z = np.array([[np.cos(np.pi/4), -np.sin(np.pi/4)], [np.sin(np.pi/4), np.cos(np.pi/4)]])
    # rot_z = rot_z.T
    # rotate the gradient data
    # Z_hat_x = np.cos(np.pi/4)*Z_hat_x + np.sin(np.pi/4)*Z_hat_y
    # Z_hat_y = -np.sin(np.pi/4)*Z_hat_x + np.cos(np.pi/4)*Z_hat_y
    # Convolve the gradient data with a Gaussian filter to smooth the data
    # Z_hat_x = scipy.ndimage.gaussian_filter(Z_hat_x, sigma=6)
    # Z_hat_y = scipy.ndimage.gaussian_filter(Z_hat_y, sigma=6)
    # Function to create numerical differentiation matrix using central formula
    def difference_matrix(dimension, spacing):
        N = dimension
        h = spacing
        D = np.zeros((N, N))
        for i in range(N):
            if i == 0:
                D[i, i] = -3
                D[i, i + 1] = 4
                D[i, i + 2] = -1
            elif i == N-1:
                D[i, i] = 3
                D[i, i - 1] = -4
                D[i, i - 2] = 1
            else:
                D[i, i - 1] = -1
                D[i, i + 1] = 1
        D = D / (2 * h)
        return D

    # Function to create permutation matrix
    def permutation_matrix(dimension):
        N = dimension
        """Constructs the permutation matrix P_m of size (m-2)"""
        P = np.zeros((N, N - 2))  # Initialize a zero matrix of shape (m, m-2)
        P[1:N - 1, :] = np.eye(N - 2)  # Insert the identity matrix in the middle rows
        return P

    if dirichlet:
        # Create the difference matrices
        Dx = difference_matrix(Nx+2, dx)
        Dy = difference_matrix(Ny+2, dy)
        # Create the permutation matrices
        Pm = permutation_matrix(Ny+2)
        Pn = permutation_matrix(Nx+2)
        # boundary matrix
        Z_B = np.zeros((Ny+2, Nx+2))
        # pad Z_hat_x and Z_hat_y with zeros
        Z_hat_x = np.pad(Z_hat_x, 1, mode='constant', constant_values=0)
        Z_hat_y = np.pad(Z_hat_y, 1, mode='constant', constant_values=0)
        A = (Dy @ Pm).T @ (Dy @ Pm)
        B = (Dx @ Pn).T @ (Dx @ Pn)
        C = (Dy @ Pm).T @ ((Z_hat_y - Dy @ Z_B) @ Pn) + (Pm.T @ (Z_hat_x - Z_B @ Dx.T)) @ (Dx @ Pn)

    elif tikhonov > 0:
        Dx = difference_matrix(Nx, dx)
        Dy = difference_matrix(Ny, dy)
        L_x = np.eye(Nx)
        L_y = np.eye(Ny)

        # regularization parameter
        lambda_param = tikhonov
        lambda_squared = lambda_param ** 2

        # Coefficient matrices for the Sylvester equation
        A = np.matmul(Dy.T, Dy) + lambda_squared * L_y.T @ L_y
        B = np.matmul(Dx.T, Dx) + lambda_squared * L_x.T @ L_x
        C = Dy.T @ Z_hat_y + Z_hat_x @ Dx

    else:
        # Create the difference matrices
        Dx = difference_matrix(Nx, dx)
        Dy = difference_matrix(Ny, dy)
        A = np.matmul(Dy.T, Dy)
        B = np.matmul(Dx.T, Dx)
        C = np.matmul(Dy.T, Z_hat_y) + np.matmul(Z_hat_x, Dx)

    gradient_reconstruction = scipy.linalg.solve_sylvester(A, B, C)
    return gradient_reconstruction, z


# Function to add color bar to the plot
def colorbar(mappable):
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    import matplotlib.pyplot as plt
    last_axes = plt.gca()
    ax = mappable.axes
    fig = ax.figure
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad='5%')
    # number of levels in the color bar
    # set number of ticklabels to 5
    cbar_ticks = MaxNLocator(nbins=5)
    cbar = fig.colorbar(mappable, cax=cax, orientation='vertical', ticks=cbar_ticks)
    cax.set_title('Height (um)', fontsize='small')
    cax.tick_params(labelsize='x-small')
    plt.sca(last_axes)

    return cbar

# Background subtraction
def remove_background(x, y, data, degree):
    # fit a N-degree 2 dimensional polynomial to the data
    # Create the design matrix for a 2D polynomial of given degree
    poly = PolynomialFeatures(degree=degree)
    input_pts = np.stack([x.flatten(), y.flatten()]).T
    in_features = poly.fit_transform(input_pts)
    # Linear regression
    reg = LinearRegression(fit_intercept=False)
    reg.fit(in_features, data.flatten())
    # Evaluate the polynomial on the grid
    Z = reg.predict(poly.transform(input_pts))
    # Subtract the polynomial from the data
    data = data - np.reshape(Z, x.shape)
    return data


def main():
    root = tk.Tk()
    root.withdraw()
    filename = filedialog.askopenfilename()
    with open(filename, 'rb') as f:
        plate_data = pickle.load(f)
    # grid spacing
    Nx = plate_data.num_nodes_x
    Ny = plate_data.num_nodes_y
    dx = plate_data.spacing_x
    dy = plate_data.spacing_y
    x, y = plate_data.x_grid, plate_data.y_grid
    # Compute the surface profile Z using a Sylvester equation of the form AX + XB = C
    Z_calc, z = sylvester_reconstruction(plate_data, dirichlet=False)
    keyence_data = scipy.io.loadmat(
        r"D:\Users\Meet\Documents\PycharmProjects\BSD\NCSU scans\registered_keyence_B21_top.mat")
    keyence_heights = keyence_data['transformed_image'] * 1000
    keyence_heights = keyence_heights - np.mean(keyence_heights)
    z = keyence_heights
    Z_calc = Z_calc * 1000
    # flip axis

    Z_calc = np.flip(Z_calc, axis=0)
    # Z_calc = remove_background(x, y, Z_calc, 2)
    # center z and Z_calc about 0
    z = z - np.mean(z)
    Z_calc = Z_calc - np.mean(Z_calc)
    # Z_calc = sharpen(Z_calc, radius=3, amount=5, preserve_range=True)
    beam_size = 270  # um
    pixel_size = 0.06 # mm
    sigma = (beam_size / 1000) / pixel_size
    kernel_size = int(4.0 * sigma + 0.5)
    psf = gaussian_blur_kernel(sigma)
    # Plot the z, Z_calc and Z_calc - z
    # open matlab reconstruction using scipy io
    bse_matlab = scipy.io.loadmat(r'D:\Users\Meet\Documents\PycharmProjects\BSD\NCSU scans\B2-1_section1_top\Layer_1_normsplit.mat')
    # pad the image to avoid border effects
    Z_bse = bse_matlab['surf_removed_background']
    Z_bse = (Z_bse) * 1000
    padded_plate = np.pad(Z_bse, kernel_size // 2, mode='edge')
    # deconvolve the image

    Z_bse, _ = restoration.unsupervised_wiener(padded_plate, psf, clip=False)
    # clip the image to remove the padding
    Z_bse = Z_bse[kernel_size // 2:-kernel_size // 2, kernel_size // 2:-kernel_size // 2]
    # rotate the image
    # Z_bse = Z_bse.T

    # clip bse to same size as Z_calc in the middle
    Z_bse = Z_bse[Z_bse.shape[0]//2 - Z_calc.shape[0]//2:Z_bse.shape[0]//2 + Z_calc.shape[0]//2, Z_bse.shape[1]//2 - Z_calc.shape[1]//2-1:Z_bse.shape[1]//2 + Z_calc.shape[1]//2]
    z = z[z.shape[0]//2 - Z_calc.shape[0]//2:z.shape[0]//2 + Z_calc.shape[0]//2, z.shape[1]//2 - Z_calc.shape[1]//2-1:z.shape[1]//2 + Z_calc.shape[1]//2]
    Z_bse = Z_bse - np.mean(Z_bse)
    Z_calc = Z_calc - np.mean(Z_calc)
    z = z - np.mean(z)
    fig, axs = plt.subplot_mosaic([['ax1', 'ax2', 'ax3'], ['ax4', 'ax4', 'ax5']])
    # fig size 10, 6
    fig.set_size_inches(10, 6)
    ax1 = axs['ax1']
    ax2 = axs['ax2']
    ax3 = axs['ax3']
    ax4 = axs['ax4']
    ax5 = axs['ax5']

    min_val = np.min([np.min(z), np.min(Z_bse)])
    max_val = np.max([np.max(z), np.max(Z_bse)])
    levels = np.linspace(min_val, max_val, 100)
    im1 = ax1.contourf(x, y, z, levels=levels, cmap='jet', origin='lower', vmin=min_val, vmax=max_val)
    # draw horizontal line at y = 1.5
    ax1.hlines(y=0, xmin=plate_data.x_min, xmax=plate_data.x_max, color='k', linestyle='--')
    ax1.vlines(x=0, ymin=plate_data.y_min, ymax=plate_data.y_max, color='k', linestyle='--')
    im2 = ax2.contourf(x, y, Z_bse, levels=levels, cmap='jet', origin='lower', vmin=min_val, vmax=max_val)
    im3 = ax3.contourf(x, y, z-Z_bse, levels=100, cmap='viridis', origin='lower')
    # Use the same color bar levels for ax1 and ax2
    # titles
    ax1.set_title('Experiment')
    ax2.set_title('Model')
    ax3.set_title('Difference')
    # aspect ratio and axis labels
    for ax in [ax1, ax2, ax3]:
        ax.set_aspect('equal')
        if ax == ax1:
            ax.set_ylabel('y (mm)')
        ax.set_xlabel('x (mm)')


    # prevent axis labels from being cut off or overlapped with other subplots
    #fig.tight_layout()
    # Add a color bar
    colorbar(im1)
    colorbar(im2)
    colorbar(im3)
    #plt.show()
    #create function to center data
    center_function = lambda some_data: some_data - some_data.mean()
    # save Z_calc to a pickle file
    with open(filename[0:-4]+'zcalc.pkl', 'wb') as f:
        pickle.dump(Z_calc, f)

    # high_res_filename = filedialog.askopenfilename()
    # with open(high_res_filename, 'rb') as f:
    #     high_res_data = pickle.load(f)
    #
    # h_high_res = np.array(high_res_data[0]/1000, dtype=float)
    #
    # # redefine xgrid_high_res and ygrid_high_res with the minimum and maximum values of x and y
    # x_high_res = np.linspace(plate_data.x_min, plate_data.x_max, h_high_res.shape[1])
    # y_high_res = np.linspace(plate_data.y_min, plate_data.y_max, h_high_res.shape[0])
    # x_high_res, y_high_res = np.meshgrid(x_high_res, y_high_res)
    # ax5.plot(x_high_res[1], center_function(h_high_res[int(h_high_res.shape[0]/2), :]), color='b', linestyle=':')
    # ax4.plot(y_high_res[:, 1], center_function(h_high_res[:, int(h_high_res.shape[1]/2)]), color='b', linestyle=':')

    # [min_val, max_val] = [-200, 150]
    # plot vertical centerline, horizontal centerline and diagonal in 3 plots
    #fig, (ax4, ax5, ax6) = plt.subplots(1, 3)
    # plot along ax5 and ax4 using gridspec

    ax5.plot(y[:, 1], z[:, int(Nx/2)], color='k', linestyle='--')
    ax5.plot(y[:, 1], Z_calc[:, int(Nx/2)], color='r')
    ax5.plot(y[:, 1], Z_bse[:, int(Nx/2)], color='b', linestyle=':')
    ax5.set_title('Vertical line')
    ax4.set_xlabel('x (mm)')
    ax4.set_ylabel('z (um)')
    ax4.set_ylim([min_val, max_val])
    ax5.set_ylim([min_val, max_val])

    ax4.plot(x[1], z[int(Ny/2), :], color='k', linestyle='--')
    ax4.plot(x[1], Z_calc[int(Ny/2), :], color='r')
    ax4.plot(x[1], Z_bse[int(Ny/2), :], color='b', linestyle=':')
    ax4.set_title('Horizontal line')
    ax5.set_xlabel('y (mm)')
    ax5.set_ylabel('z (um)')

    ax4.legend(['Keyence data', 'Simulation', 'Experiment Reconstruction'], loc='lower right', edgecolor='black', fancybox=False)
    plt.tight_layout()
    for ax in [ax4, ax5]:
        ax.label_outer()

    # print the mean squared error and the maximum error between the experiment and the model
    rmse = np.sqrt(np.mean((z - Z_bse)**2))
    max_error = np.max(np.abs(z - Z_bse))
    print('Mean squared error:', rmse)
    print('Maximum error:', max_error)
    # fig title
    # extract parameters from the filename
    filename_s = filename.split('_')
    #dist = filename_s[2][0:-2]
    #dist = str(0)
    #beam = filename_s[-3][0:-2]
    #sigma = filename_s[-1][0:-6]
    plt.show(block=True)

    # save the figure
    fig.savefig(filename[0:-3]+'png')


if __name__== '__main__':
    main()