from bse_recon import detector_from_inp, plot_detector_2d, plot_detector_3d, apply_science_style


def main():
    apply_science_style()  # safe even if scienceplots isn't installed
    plate = detector_from_inp("detector_geometry.inp")  # change to your file
    plot_detector_2d(plate)
    plot_detector_3d(plate)


if __name__ == "__main__":
    main()