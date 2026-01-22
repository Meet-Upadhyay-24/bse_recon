# # Function to calculate angles
# def process_element(args):
#     num_element, element, electron_source, surface_plate = args
#     # Calculate the angles of incidence and scattering
#     # Calculate the angle of incidence
#     theta = np.zeros((surface_plate.num_nodes_y, surface_plate.num_nodes_x))
#     alpha = np.zeros((surface_plate.num_nodes_y, surface_plate.num_nodes_x))
#     beta = np.zeros((surface_plate.num_nodes_y, surface_plate.num_nodes_x))
#     dot_product = np.zeros((surface_plate.num_nodes_y, surface_plate.num_nodes_x))
#     for x_node in range(surface_plate.num_nodes_x):
#         for y_node in range(surface_plate.num_nodes_y):
#             # Calculate the angle of incidence
#             node_position = [surface_plate.x_grid[y_node, x_node], surface_plate.y_grid[y_node, x_node],
#                              surface_plate.heights[y_node, x_node]]
#             vector_pe = electron_source.position - node_position
#             vector_pe = vector_pe / vector_pe[2]
#             vector_d = element.centroid - node_position
#             vector_d = vector_d / vector_d[2]
#             vector_ns = surface_plate.surface_normal[y_node, x_node]
#             norm_vector_ns = norm(vector_ns)
#             norm_vector_pe = norm(vector_pe)
#             norm_vector_d = norm(vector_d)
#
#             # Dot product for intensity
#             dot_product[y_node, x_node] = np.dot(vector_ns, vector_d) / norm_vector_ns
#
#             theta[y_node, x_node] = np.arccos(np.dot(vector_pe, vector_ns) / (norm_vector_pe * norm_vector_ns))
#
#             # Calculate the angle between the surface normal and the detector plate
#             beta[y_node, x_node] = np.arccos(np.dot(vector_d, vector_ns) / (norm_vector_d * norm_vector_ns))
#
#             # Calculate the reflection of the pe vector about the ns vector
#             vector_pe_reflected = vector_pe - 2 * np.dot(vector_pe, vector_ns) * vector_ns
#             vector_pe_reflected = vector_pe_reflected / vector_pe_reflected[2]
#             norm_vector_pe_reflected = norm(vector_pe_reflected)
#             # Calculate the angle between the reflected pe vector and the vector_d
#             alpha[y_node, x_node] = np.arccos(
#                 np.dot(vector_pe_reflected, vector_d) / (norm_vector_pe_reflected * norm_vector_d))
#
#     return num_element, theta, alpha, beta, dot_product
#
#
# # Parallelize the loop
# def calc_angles(electron_source, detector_plate, surface_plate):
#     args = [(num_element, element, electron_source, surface_plate) for num_element, element in
#             enumerate(detector_plate.elements)]
#
#     with ProcessPoolExecutor() as executor:
#         results = list(executor.map(process_element, args, chunksize=10))
#
#     # Initialize arrays to store results
#     num_elements = len(detector_plate.elements)
#     theta = np.zeros((surface_plate.num_nodes_y, surface_plate.num_nodes_x, num_elements))
#     alpha = np.zeros((surface_plate.num_nodes_y, surface_plate.num_nodes_x, num_elements))
#     beta = np.zeros((surface_plate.num_nodes_y, surface_plate.num_nodes_x, num_elements))
#     dot_product = np.zeros((surface_plate.num_nodes_y, surface_plate.num_nodes_x, num_elements))
#
#     # Collect results
#     for num_element, theta_res, alpha_res, beta_res, dot_product_res in results:
#         theta[:, :, num_element] = theta_res
#         alpha[:, :, num_element] = alpha_res
#         beta[:, :, num_element] = beta_res
#         dot_product[:, :, num_element] = dot_product_res
#
#     return theta, alpha, beta, dot_product
#
# # Solid angle subtended by the detector plate at the node
# def old_solid_angle(detector_plate, surface_plate):
#     # solid angle subtended by the detector plate at the node
#     solid_angles = np.zeros((surface_plate.num_nodes_y, surface_plate.num_nodes_x, len(detector_plate.elements)))
#     for num_element, element in enumerate(detector_plate.elements):
#         for x_node in range(surface_plate.num_nodes_x):
#             for y_node in range(surface_plate.num_nodes_y):
#                 node_position = [surface_plate.x_grid[y_node, x_node], surface_plate.y_grid[y_node, x_node],
#                                  surface_plate.heights[y_node, x_node]]
#                 v1 = element.node1.position - np.array([node_position[0], node_position[1], node_position[2]])
#                 v2 = element.node2.position - np.array([node_position[0], node_position[1], node_position[2]])
#                 v3 = element.node3.position - np.array([node_position[0], node_position[1], node_position[2]])
#                 numerator = np.dot(v1, np.cross(v2, v3))
#                 denominator = np.linalg.norm(v1) * np.linalg.norm(v2) * np.linalg.norm(v3) + np.dot(v1, v2) * np.linalg.norm(v3) + np.dot(v1, v3) * np.linalg.norm(v2) + np.dot(v2, v3) * np.linalg.norm(v1)
#                 so    lid_angles[y_node, x_node, num_element] = 2 * np.arctan2(numerator, denominator)
#     # absolute value of solid angles
#     solid_angles = np.where(solid_angles < 0, -solid_angles, solid_angles)
#     return solid_angles

# def plate_electrons(electron_source, plate, detector_plate_elements):
#     plate_result = calculate_num_electrons(electron_source, detector_plate_elements, plate)
#     # assign the number of electrons to the plate nodes
#     for i, node in enumerate(plate.nodes):
#         node.num_electrons = np.sum(plate_result[i, :, :])  # sum over x and y nodes
#
#
# def det_electrons(electron_source, plate_node, detector_plate):
#     det_result = calculate_num_electrons(electron_source, detector_plate, plate_node)
#     # assign the number of electrons to the plate nodes
#     for i, node in enumerate(plate_node.nodes):
#         node.num_electrons = np.sum(det_result[i, :, :])  # sum over x and y nodes
#
#
# # Function for corrected detector image
# def corrected_detector_image(electron_source, surface_plate, corrector_plate, detector_plate_elements):
#     for node_plate, node_corrector in zip(surface_plate.nodes, corrector_plate.nodes):
#         for element in detector_plate_elements:
#             vector_d = (element.centroid - [node_plate.position[0], node_plate.position[1], node_plate.height])
#             vector_d = vector_d / vector_d[2]
#             theta, alpha, beta = np_calc_angles(electron_source, element, node_plate)
#             theta_0, alpha_0, beta_0 = np_calc_angles(electron_source, element, node_corrector)
#             eta_ratio = (averaged_back_scatter_coefficient(theta) * solid_angle(element, node_plate)) / \
#                         (averaged_back_scatter_coefficient(theta_0) * solid_angle(element, node_corrector))
#             node_plate.intensity += eta_ratio * (np.dot(node_plate.surface_normal, vector_d) /
#                                                  node_plate.surface_normal_magnitude)
#         node_plate.intensity = node_plate.intensity / len(detector_plate_elements)