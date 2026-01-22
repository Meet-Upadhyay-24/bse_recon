# Description: This script generates a synthetic surface plate with a sinusoidal wave and reconstructs the surface plate using the Sylvester equation.
import numpy as np
from pyreadline3 import Readline
import subprocess
import matplotlib.pyplot as plt
readline = Readline()
readline.parse_and_bind("tab: complete")
import os
SMALL_SIZE = 14
MEDIUM_SIZE = 16
BIGGER_SIZE = 18

# dpi


plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

def rlinput(prompt, prefill=''):
    readline.set_startup_hook(lambda: readline.insert_text(prefill))
    try:
        return input(prompt)
    finally:
        readline.set_startup_hook()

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


def detector_plate_variable(vra, dia, height, translate):
    # Create a detector plate from the file Job-1.inp
    detector_plate = detector_from_inp('detector_geometry.inp')
    # scale detector plates to diameter
    diameter = dia
    detector_plate.scale_to_diameter(diameter)

    # create 4 detector plates by deep copying the original detector plate
    detector_plate_l = copy.deepcopy(detector_plate)
    detector_plate_r = copy.deepcopy(detector_plate)
    detector_plate_t = copy.deepcopy(detector_plate)
    detector_plate_b = copy.deepcopy(detector_plate)

    # rotate detector plates
    vertical_rotation_angle = vra
    detector_plate_l.rotate_nodes(-vertical_rotation_angle, 'y')
    detector_plate_r.rotate_nodes(vertical_rotation_angle, 'y')
    detector_plate_t.rotate_nodes(-vertical_rotation_angle, 'x')
    detector_plate_b.rotate_nodes(vertical_rotation_angle, 'x')

    # translate detector plates
    height_change = height
    detector_plate_l.translate_nodes(-translate, 0, height_change)
    detector_plate_r.translate_nodes(translate, 0, height_change)
    detector_plate_t.translate_nodes(0, translate, height_change)
    detector_plate_b.translate_nodes(0, -translate, height_change)

    # rotate detector plates about z axis
    horizontal_rotation_angle = 0
    detector_plate_t.rotate_nodes(horizontal_rotation_angle, 'z')
    detector_plate_b.rotate_nodes(horizontal_rotation_angle, 'z')
    detector_plate_l.rotate_nodes(horizontal_rotation_angle, 'z')
    detector_plate_r.rotate_nodes(horizontal_rotation_angle, 'z')
    electron_source = ElectronSource(position=[0, 0, 1600], voltage=30e3, current=10e-3, dwell_time=0.4e-6, transimpedance=1e5)

    # create a surface plate
    plate_origin_polar = [0, 0]  # polar coordinates (radius, angle in radians)
    plate_origin = [plate_origin_polar[0]*np.cos(plate_origin_polar[1]), plate_origin_polar[0]*np.sin(plate_origin_polar[1])]
    x_min = plate_origin[0] - 10
    x_max = plate_origin[0] + 10
    y_min = plate_origin[1] - 10
    y_max = plate_origin[1] + 10

    num_nodes_x = 200
    num_nodes_y = 200
    surface_plate = SurfacePlateGrid(num_nodes_x, num_nodes_y, x_min, x_max, y_min, y_max)
    # set the heights of the surface plate
    surface_plate.set_heights(0.5)
    surface_plate.calc_surface_normal()

    corrector_plate = SurfacePlateGrid(num_nodes_x, num_nodes_y, x_min, x_max, y_min, y_max)
    corrector_plate.set_heights(0)
    corrector_plate.calc_surface_normal()
    detectors = [detector_plate_l, detector_plate_t, detector_plate_r, detector_plate_b]
    plot_schematic(surface_plate, detectors, electron_source)


    # test calc_angles function
    # plot the surface plate heights
    # measure the time taken to calculate the scattering function
    start = time.time()
    difference_image(electron_source, surface_plate, corrector_plate, detectors, dw=translate, dh=height_change)
    end = time.time()
    print('Time taken to calculate scattering function:', end-start)

    Z_calc, z = sylvester_reconstruction(surface_plate, dirichlet=True, tikhonov=False)
    # Z_calc = remove_background(surface_plate.x_grid, surface_plate.y_grid, Z_calc, 2)
    # multiply Z_calc and z by 1000 to convert to microns
    Z_calc = Z_calc*1000
    z = z*1000
    # Z_calc = Z_calc - Z_calc.mean()
    # z = z - z.mean()

    min_val = np.min(z)
    max_val = np.max(z)+1e-6
    print(z)
    print(min_val, max_val)
    levels = np.linspace(min_val, max_val, 50)
    fig = plt.figure(figsize=(10, 15))
    ax = fig.add_subplot(231, projection='3d')
    # contour = ax.contourf(surface_plate.x_grid, surface_plate.y_grid, z, levels=levels, cmap='jet', origin='lower', vmin=min_val, vmax=max_val)
    surf = ax.plot_surface(surface_plate.x_grid, surface_plate.y_grid, z, edgecolor='none', cmap='viridis', antialiased=True)
    # ax.set_aspect('equal')
    ax.set_box_aspect([1, 1, 0.1])
    ax.set_title('Synthetic surface plate')
    ax.set(xlabel='x (mm)', ylabel='y (mm)', zlabel='z (um)', xlim=[surface_plate.x_min, surface_plate.x_max], ylim=[surface_plate.y_min, surface_plate.y_max], zlim=[min_val, max_val])
    # ax.set_zlim(-0.1, 0.1)
    # cbar1 = fig.colorbar(surf, shrink=0.5, aspect=10)
    # cbar1.ax.set_ylabel('Height (um)')
    # colorbar titles

    # plt.colorbar(contour, ax=ax, cax=fig.add_axes([0.9, 0.1, 0.03, 0.8]))
    ax2 = fig.add_subplot(232)
    contour2 = ax2.contourf(surface_plate.x_grid, surface_plate.y_grid, Z_calc, levels=levels, cmap='jet', origin='lower', vmin=min_val, vmax=max_val, extend='both')
    ax2.set_aspect('equal')
    # add a horizontal line at y = 0
    ax2.hlines(y=(surface_plate.y_max+surface_plate.y_min)/2, xmin=surface_plate.x_min, xmax=surface_plate.x_max, color='k', linestyle='--')
    # add a vertical line at x = 0
    ax2.vlines(x=(surface_plate.x_max+surface_plate.x_min)/2, ymin=surface_plate.y_min, ymax=surface_plate.y_max, color='k', linestyle='--')
    ax2.set_title('Reconstructed surface plate')
    cbar2 = plt.colorbar(contour2, format="%3d")
    cbar2.ax.set_ylabel('Height (um)')
    ax3 = fig.add_subplot(233)
    average_limit = (np.max(np.abs(Z_calc-z)))
    contour3 = ax3.contourf(surface_plate.x_grid, surface_plate.y_grid, z-Z_calc, levels=50, cmap='viridis', origin='lower')
    ax3.set_aspect('equal')
    cbar3 = plt.colorbar(contour3, format="%1.2f")
    cbar3.ax.set_ylabel('Height difference (um)')
    ax3.set_title('Difference')
    plt.show()
    # plot center line
    ax4 = fig.add_subplot(234)
    ax4.plot(surface_plate.x_grid[0, :], Z_calc[int(num_nodes_x/2), :], label='Model')
    ax4.plot(surface_plate.x_grid[0, :], z[int(num_nodes_x/2), :], label='Synthetic data')
    ax4.set_xlabel('x (mm)')
    ax4.set_ylabel('z (mm)')
    ax4.legend()
    ax4.set_title('Horizontal Center line')
    # plot center line
    ax5 = fig.add_subplot(235)
    ax5.plot(surface_plate.y_grid[:, 0], Z_calc[:, int(num_nodes_y/2)], label='Model')
    ax5.plot(surface_plate.y_grid[:, 0], z[:, int(num_nodes_y/2)], label='Synthetic data')
    ax5.set_xlabel('y (mm)')
    ax5.set_ylabel('z (um)')
    ax5.legend()
    ax5.set_title('Vertical Center line')

    # plot difference line
    ax6 = fig.add_subplot(236)
    ax6.plot(surface_plate.x_grid[0, :], z[int(num_nodes_x/2), :] - Z_calc[int(num_nodes_x/2), :], label='Difference')
    ax6.set_xlabel('x (mm)')
    ax6.set_ylabel('Height difference (um)')
    ax6.legend()
    ax6.set_title('Horizontal Center line difference')


    # colorbar titles

    fig.suptitle('Vertical rotation angle: '+str(vertical_rotation_angle)+' degrees, Height change: '+str(height_change)+' mm, Detector size: '+str(dia)+' mm' + '\n' + 'Translate: '+str(translate)+' mm')
    # tight layout
    plt.tight_layout()
    # plt.show(block=True)
    # suppress plot window

    plt.close('all')


    # save the surface plate heights to a file
    # save the surface plate to a pickle file
    save_folder = 'D:/Users/Meet/Documents/PycharmProjects/BSD/Detector variation/Oct28/'


    # save figure
    fig.savefig(save_folder+'vra_'+str(vertical_rotation_angle)+'h_'+str(height_change)+'dia_'+str(dia)+'tra_'+str(translate)+'.png')
    # save the surface plate to a pickle file
    try:
        with open(save_folder+'vra_'+str(vertical_rotation_angle)+'h_'+str(height_change)+'dia_'+str(dia)+'tra_'+str(translate)+'pxl'+str(num_nodes_x)+'diff.pkl', 'xb') as f:
            pickle.dump(Z_calc-z, f)
    except FileExistsError:
        print('File already exists')
        # add a number to the filename
        new_filename = rlinput('Enter a new filename: ', 'vra_'+str(vertical_rotation_angle)+'h_'+str(height_change)+'dia_'+str(dia)+'tra_'+str(translate)+'diff')
        with open(new_filename+'.pkl', 'xb') as f:
            pickle.dump(Z_calc-z, f)

    rmse = np.sqrt(np.mean((Z_calc-z)**2))
    mean_error = np.mean(Z_calc-z)
    max_error = np.max(np.abs(Z_calc-z))
    errors = [rmse, mean_error, max_error]
    print('RMSE:', errors[0], 'Mean error:', errors[1], 'Max error:', errors[2], 'Translate:', translate)
    return errors

if __name__ == '__main__':
    # add the parent directory to the path
    import matplotlib.pyplot as plt
    from surf_reconstruction import *
    import sys
    from det_funcs import *
    from main_arrays_parallel import *
    import pickle
    import time
    sys.path.append('..')

    vertical_list = [0, 25, 50, 75]
    height_change = [80, 120, 160, 200]
    detector_size = [20, 40, 60, 80]
    horizontal_list = [50, 100, 150, 200]
    # vertical_list = [75]
    # height_change = [100]
    # detector_size = [60]
    # horizontal_list = [150]
    for vra in vertical_list:
        for height in height_change:
            for translate in horizontal_list:
                for dia in detector_size:
                    print('Vertical rotation angle: ', vra)
                    print('Height change: ', height)
                    print('Detector size: ', dia)
                    errors = detector_plate_variable(vra, dia, height, translate)
                    # write errors to a file in a csv format
                    with open('sin_wave_errors.csv', 'a') as f:
                        f.write(str(vra)+','+str(height)+','+str(dia)+','+str(errors[0])+','+str(errors[1])+','+str(errors[2])+'\n')